"""Precompute Grounding DINO boxes and their crop vectors for every corpus image and known label.

Labels: person and movable countable objects (cup, bowl, plate, bottle, pot, pan); fixtures and any other
object are still detected on demand, and fixture states come from the VLM metadata. QA spends most of a distinct-count question running Grounding DINO on the CPU (8-10 s per image)
and encoding the person crops. This tool does both once, offline, exactly as QA does them:

  * boxes: OnDemandDetector._detect per label (same thresholds as at query time);
  * crops: the oriented, 1024-px evidence image of EvidenceLoader, cut by prepare_object_crops,
    for the boxes QA uses (score >= DETECTION_SCORE, overlapping boxes merged, at most 40);
  * vectors: the embedding model of the app (EMBED_MODEL_NAME / EMBED_PRETRAINED), L2-normalized.

The app loads the result from PERSON_CROPS_DIR (default data/person-crops). Images found there skip
Grounding DINO and crop encoding; any other image still uses the on-demand path.

The run is resumable: progress is saved every --save-every images to <out>/partial.json and a
restarted run continues where it stopped. On a GPU (Kaggle/Colab) the full corpus takes minutes;
on this CPU expect several hours, so prefer a GPU or run overnight.

Usage:
  python tools/build_person_crops.py                       # whole corpus, settings from .env
  python tools/build_person_crops.py --limit 50            # quick trial
  python tools/build_person_crops.py --images /kaggle/input/castle5000/images --ids data/ids.json \
      --out /kaggle/working/person-crops --model-dir IDEA-Research/grounding-dino-tiny
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import Settings  # noqa: E402
from app.ondemand_detector import OnDemandDetector  # noqa: E402
from app.person_crops import SCHEMA, qa_label_boxes  # noqa: E402
from app.search_conditions import canonical_label  # noqa: E402
from app.qa_evidence import EvidenceLoader  # noqa: E402
from app.qa_people import prepare_object_crops  # noqa: E402
from app.schemas import QARegion  # noqa: E402

DETECTOR = "IDEA-Research/grounding-dino-tiny"
COUNTABLE_LABELS = ["person", "cup", "bowl", "plate", "bottle", "pot", "pan"]


def resolve_model_dir(value):
    path = Path(value)
    if path.exists():
        return path
    from huggingface_hub import snapshot_download  # Only when given a hub id, e.g. on Kaggle.
    return Path(snapshot_download(value))


def main():
    settings = Settings(_env_file=ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, default=settings.images_dir)
    parser.add_argument("--ids", type=Path, default=settings.ids_path)
    parser.add_argument("--out", type=Path, default=getattr(settings, "person_crops_dir", ROOT / "data" / "person-crops"))
    parser.add_argument("--model-dir", default=str(settings.detection_model_dir))
    parser.add_argument("--embed-model", default=settings.embed_model_name)
    parser.add_argument("--embed-pretrained", default=settings.embed_pretrained)
    parser.add_argument("--max-side", type=int, default=settings.qa_image_max_side)
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = physical cores, max 8)")
    parser.add_argument("--limit", type=int, default=0, help="only the first N images (trial run)")
    parser.add_argument("--save-every", type=int, default=25)
    # Movable, countable things only. Fixtures (refrigerator, stove, sink, faucet, table) never move in a
    # fixed camera and Grounding DINO boxes them badly (a "refrigerator" spanning the right third of the
    # frame at 0.44); their state (open, in use) comes from the VLM metadata instead.
    parser.add_argument("--labels", default=",".join(COUNTABLE_LABELS))
    args = parser.parse_args()

    ids = json.loads(args.ids.read_text(encoding="utf-8"))
    todo_ids = ids[:args.limit] if args.limit else ids
    labels = list(dict.fromkeys(canonical_label(x) for x in args.labels.split(",") if canonical_label(x)))
    args.out.mkdir(parents=True, exist_ok=True)
    partial_path, partial_vectors = args.out / "partial.json", args.out / "partial_vectors.npy"
    partial = json.loads(partial_path.read_text(encoding="utf-8")) if partial_path.exists() else {}
    if partial.get("embed_model") not in (None, args.embed_model) or partial.get("schema") not in (None, SCHEMA):
        raise SystemExit("partial.json was made with another model or format; delete it to start over")
    partial.update(schema=SCHEMA, embed_model=args.embed_model)
    done = partial.setdefault("images", {})  # image -> label -> {"rows": [...], "vectors": [row in partial_vectors]}
    stored = list(np.load(partial_vectors)) if partial_vectors.exists() else []

    import open_clip
    import torch

    images_dir = args.images.resolve()
    # Detector and crops index images by file name directly under the images folder.
    paths = {p.name: p for p in images_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    flat = all(paths.get(i) is not None and paths[i].parent == images_dir for i in todo_ids[:20])
    if not flat:
        raise SystemExit(f"Images must sit directly in {images_dir} (as the app expects)")

    detector = OnDemandDetector(images_dir, resolve_model_dir(args.model_dir), threads=args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(detector.threads)
    model, _, preprocess = open_clip.create_model_and_transforms(args.embed_model, pretrained=args.embed_pretrained,
                                                                 device=device)
    model.eval()
    loader = EvidenceLoader(images_dir, lambda _: True, max_side=args.max_side)

    from app.qa_reasoning import Observation

    def save():
        partial_path.write_text(json.dumps(partial), encoding="utf-8")
        np.save(partial_vectors, np.asarray(stored, dtype=np.float16).reshape(len(stored), -1))

    started, count = time.monotonic(), 0
    pending = [i for i in todo_ids if any(label not in done.get(i, {}) for label in labels)]
    print(f"labels {labels}; {len(todo_ids) - len(pending)} done, {len(pending)} to go on {device}", flush=True)
    for image_id in pending:
        entry = done.setdefault(image_id, {})
        item = None
        for label in labels:
            if label in entry:
                continue
            rows = detector._detect(paths[image_id], label)
            boxes = qa_label_boxes(rows, label)
            vectors = []
            if boxes:
                item = item or loader.load_for_image(image_id, "", image_id, None, False).items[0]
                observation = Observation(image_id=image_id, context_match="yes", observation="", count_visibility="partial",
                                          regions=[QARegion(label=f"D{k + 1}", box=b) for k, b in enumerate(boxes)])
                keys, crops = prepare_object_crops([observation], {image_id: item}, max_people=10_000)
                encoded = {}
                if crops:
                    with torch.no_grad():
                        batch = torch.stack([preprocess(c) for c in crops]).to(device)
                        feats = model.encode_image(batch)
                        feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    encoded = dict(zip(keys, feats.float().cpu().numpy()))
                for k in range(len(boxes)):
                    if (image_id, k) in encoded:
                        stored.append(encoded[(image_id, k)])
                        vectors.append(len(stored) - 1)
                    else:
                        vectors.append(None)
            entry[label] = {"rows": rows, "vectors": vectors}
        count += 1
        if count % args.save_every == 0 or count == len(pending):
            save()
            rate = (time.monotonic() - started) / count
            print(f"{len(todo_ids) - len(pending) + count}/{len(todo_ids)}  {rate:.1f} s/image  "
                  f"eta {rate * (len(pending) - count) / 60:.0f} min", flush=True)

    # Assemble: detections per label for every processed image, one float16 vector per QA box.
    detections, crops, vectors = {label: {} for label in labels}, [], []
    for image_id in todo_ids:
        for label in labels:
            entry = done[image_id][label]
            detections[label][image_id] = entry["rows"]
            for box, row in zip(qa_label_boxes(entry["rows"], label), entry["vectors"]):
                if row is not None:
                    crops.append({"id": image_id, "label": label, "box": box})
                    vectors.append(stored[row])
    array = np.asarray(vectors, dtype=np.float16).reshape(len(vectors), -1)
    np.save(args.out / "vectors.npy", array)
    (args.out / "crops.json").write_text(json.dumps(crops), encoding="utf-8")
    (args.out / "detections.json").write_text(json.dumps(detections), encoding="utf-8")
    manifest = {
        "schema": SCHEMA, "detector": DETECTOR, "labels": labels,
        "embed_model": args.embed_model, "embed_pretrained": args.embed_pretrained, "max_side": args.max_side,
        "num_images": len(todo_ids), "num_crops": len(crops),
        "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "complete": len(todo_ids) == len(ids),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest, indent=1))

if __name__ == "__main__":
    main()
