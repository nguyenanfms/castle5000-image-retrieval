"""Re-encode a stratified pilot of partner boxes using the Castle CLIP encoder."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

from castle.config import load_config
from castle.index import SearchIndex, atomic_json
from scripts.benchmark_kis_replay import best_rank, hybrid, read_json, score_order, unit, zscore
from scripts.benchmark_kis_sequences import SECONDS


BOX_LIMIT = 4
PILOT_SIZE = 100
FUSION_WEIGHT = 0.35


def pilot_ids(cases, clip, lexical, hidden, weight):
    # Reserve space for all reviewed targets, plus top and medium-ranked distractors per case.
    selected = dict.fromkeys(image for case in cases for image in case["targets"])
    stage = SECONDS.index(60)
    for depth in (0, 9, 49, 99, 199):
        for i in range(len(cases)):
            j = i * len(SECONDS) + stage
            scores = hybrid(clip[j], lexical[j], weight)
            scores[hidden] = -np.inf
            selected[int(score_order(scores)[depth])] = None
            if len(selected) == PILOT_SIZE:
                return list(selected)
    raise ValueError("Could not create the stratified pilot sample.")


def box_overlap(a, b):
    overlap = math.prod(max(0, min(a[i + 2], b[i + 2]) - max(a[i], b[i])) for i in (0, 1))
    area = lambda box: (box[2] - box[0]) * (box[3] - box[1])
    return overlap / (area(a) + area(b) - overlap)


def select_boxes(proposals):
    selected = []
    for kind, quota in (("person", 2), ("object", BOX_LIMIT)):
        usable = sorted((row for row in proposals if row["kind"] == kind),
                        key=lambda row: -row["confidence"])
        for row in usable:
            if any(box_overlap(row["box"], item["box"]) >= 0.85 for item in selected):
                continue
            selected.append(row)
            if len(selected) >= quota:
                break
    return selected


def load_boxes(folder, pilot, indexed):
    manifest = read_json(folder / "manifest.json")
    if manifest["schema"] != "siglip-regions-v1" or not manifest["complete"]:
        raise ValueError("Unexpected or incomplete partner proposal manifest.")
    path = folder / "regions.json"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["regions_sha256"]:
            raise ValueError("Partner proposals do not match the manifest hash.")
    proposals = read_json(path)
    if len(proposals) != manifest["num_regions"]:
        raise ValueError("Wrong number of proposals.")
    kept = defaultdict(list)
    coverage = defaultdict(Counter)
    kinds, vocabulary, images = Counter(), Counter(), set()
    for proposal in proposals:
        name, kind, box = (proposal[key] for key in ("id", "kind", "box"))
        if len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
            raise ValueError(f"Invalid normalized xyxy box for {name}.")
        if kind not in ("person", "object") or not math.isfinite(proposal["confidence"]):
            raise ValueError(f"Invalid proposal kind or confidence for {name}.")
        images.add(name)
        if name in indexed:
            coverage[kind][name] += 1
            kinds[kind] += 1
            vocabulary.update(obj["label"] for obj in proposal["objects"])
        if name in pilot:
            label = next(iter(proposal["objects"]), {}).get("label", "")
            kept[name].append({"kind": kind, "box": box, "label": label, "confidence": proposal["confidence"]})
    if len(images) != manifest["num_images"] or not indexed <= images:
        raise ValueError("Proposal image IDs do not cover the Castle index.")
    audit = {"partner_images": len(images), "indexed_images": len(indexed),
             "indexed_boxes": dict(kinds), "indexed_images_with_box": {k: len(v) for k, v in coverage.items()},
             "top_suggested_labels": vocabulary.most_common(15), "regions_sha256": manifest["regions_sha256"]}
    return {name: select_boxes(items) for name, items in kept.items()}, audit


def padded_crop(image, box):
    w, h = image.size
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * 0.2, (y2 - y1) * 0.2
    part = image.crop((max(0, int(w * (x1 - dx))), max(0, int(h * (y1 - dy))),
                       min(w, math.ceil(w * (x2 + dx))), min(h, math.ceil(h * (y2 + dy)))))
    side = max(part.size)
    canvas = Image.new("RGB", (side, side), (123, 117, 104))
    canvas.paste(part, ((side - part.width) // 2, (side - part.height) // 2))
    part.close()
    return canvas


def gpu_mib():
    try:
        value = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                        text=True, timeout=3).splitlines()[0]
        return int(value)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def encode_pilot(index, selected, boxes):
    scores, owners, timings, gpu = [], [], [], [gpu_mib()]
    for position, row in enumerate(selected):
        rec = index.records[row]
        proposals = boxes.get(rec["filename"], ())
        if not proposals:
            continue
        with Image.open(index.cfg.data_dir / rec["path"]) as original:
            with ImageOps.exif_transpose(original).convert("RGB") as image:
                if image.size != (1280, 720):
                    raise ValueError(f"Unexpected source size for {rec['filename']}: {image.size}")
                crops = [padded_crop(image, proposal["box"]) for proposal in proposals]
        start = perf_counter()
        try:
            scores.append(index.encoder.images(crops))
        finally:
            for crop in crops:
                crop.close()
        timings.append(1000 * (perf_counter() - start))
        owners.extend([position] * len(proposals))
        if position % 10 == 9:
            gpu.append(gpu_mib())
            print(f"ROI: {position + 1}/{len(selected)} pilot frames.", flush=True)
    return np.concatenate(scores), np.asarray(owners), timings, [v for v in gpu if v is not None]


def rank_pilot(vectors, owners, whole, overlap, query, lexical, weight):
    score = np.full(len(whole), -np.inf, dtype=np.float32)
    np.maximum.at(score, owners, vectors @ query)
    region = np.where(np.isfinite(score), score, whole)
    context = zscore(whole)
    merge = lambda channel: hybrid((1 - FUSION_WEIGHT) * context + FUSION_WEIGHT * zscore(channel), lexical, weight)
    return {"whole": score_order(hybrid(whole, lexical, weight)),
            "overlap": score_order(merge((overlap @ query).max(axis=1))),
            "region": score_order(merge(region))}


def metrics(rows):
    summary = {}
    for second in SECONDS:
        group = [row for row in rows if row["second"] == second]
        if not group:
            continue
        summary[second] = {
            method: {"hits": {k: sum(row["rank"][method] <= k for row in group) for k in (5, 10, 24)},
                     "median": float(np.median([row["rank"][method] for row in group]))}
            for method in ("whole", "overlap", "region")
        }
    return summary


def run(source, regions, metadata_report, out, global_encoder="clip", cached_crops=None):
    cfg = load_config()
    index = SearchIndex(cfg)
    manifest = read_json(source / "manifest.json")
    difficult = read_json(metadata_report)
    if list(manifest["records"]) != [{field: r[field] for field in ("key", "item_name", "filename")}
                                    for r in index.records] or manifest["generation"] != index.stats["generation"]:
        raise ValueError("Saved global scores use a different image index.")
    if difficult["generation"] != manifest["generation"]:
        raise ValueError("Metadata report uses a different index generation.")
    focus = {row["case_id"] for row in difficult["rows"] if row["second"] == 60 and not row["expanded_has_target"]}
    generation = manifest["generation"]
    names = [r["filename"] for r in index.records]
    hidden = np.array([name in index.hidden_filenames for name in names])
    with np.load(source / "scores.npz", allow_pickle=False) as data:
        clip, siglip, lexical = data["clip"], data["siglip"], data["bm25_match"]
    whole = clip if global_encoder == "clip" else siglip
    with np.load(cfg.artifacts_dir / f"kis_two_crops_{generation}.npz", allow_pickle=False) as data:
        if data["ids"].tolist() != [r["item_name"] for r in index.records]:
            raise ValueError("Overlapping-crop cache uses different image IDs.")
        overlap = data["vectors"]
    weight = manifest["metadata_weight"]
    selected = pilot_ids(manifest["cases"], clip, lexical, hidden, weight)
    boxes, audit = load_boxes(regions, {names[i] for i in selected}, set(names))
    print(f"Verified box archive. Pilot images: {len(selected)}, focus cases: {sorted(focus)}.", flush=True)
    if cached_crops:
        with np.load(cached_crops, allow_pickle=False) as data:
            if data["ids"].tolist() != [names[i] for i in selected]:
                raise ValueError("Cached pilot crop IDs differ")
            vectors, owners = data["vectors"].astype(np.float32), data["owners"]
        expected = np.repeat(np.arange(len(selected)), [len(boxes.get(names[i], ())) for i in selected])
        if not np.array_equal(owners, expected) or not np.isfinite(vectors).all():
            raise ValueError("Cached crop vectors differ from the pilot box manifest")
        # Recover unit query vectors from the dense scores and the original image matrix.
        query_matrix, _, rank, _ = np.linalg.lstsq(index.matrix.astype(np.float64), clip.T, rcond=None)
        if rank != index.matrix.shape[1] or not np.allclose(index.matrix @ query_matrix, clip.T, atol=1e-6):
            raise ValueError("Could not recover cached CLIP query vectors")
        queries = [unit(vector.astype(np.float32)) for vector in query_matrix.T]
        cold_ms, timings, gpu, reserved = None, [], [], None
    else:
        start = perf_counter()
        index.query_vector("a kitchen")
        cold_ms = (perf_counter() - start) * 1000
        vectors, owners, timings, gpu = encode_pilot(index, selected, boxes)
        reserved = (index.encoder.torch.cuda.max_memory_reserved() / 2**20
                    if index.encoder.device == "cuda" else None)
        np.savez_compressed(out / "pilot_regions.npz", vectors=vectors.astype(np.float16), owners=owners,
                            ids=np.asarray([names[i] for i in selected]))
        queries = [unit(index.query_vector(query)) for case in manifest["cases"] for query in case["queries"]]
    rows = []
    j = 0
    for case in manifest["cases"]:
        targets = {selected.index(i) for i in case["targets"]}
        for second in SECONDS:
            order = rank_pilot(vectors, owners, whole[j, selected], overlap[selected], queries[j],
                               lexical[j, selected], weight)
            rows.append({"case_id": case["id"], "second": second,
                         "rank": {name: best_rank(order, targets) for name, order in order.items()}})
            j += 1
    atomic_json(out / "report.json", {"generation": generation, "audit": audit,
                "global_encoder": global_encoder, "region_encoder": "clip",
                "cached_crops": str(cached_crops) if cached_crops else None,
                "pilot_size": len(selected), "pilot_boxes": boxes, "encoded_crops": len(owners),
                "focus_cases": sorted(focus), "cold_text_ms": cold_ms, "gpu_sampled_peak_mib": max(gpu, default=None),
                "frame_encode_ms_p50_p95": np.percentile(timings, [50, 95]).tolist() if timings else None,
                "codec_gpu_peak_reserved_mib": reserved, "rows": rows,
                "all": metrics(rows), "focus": metrics([row for row in rows if row["case_id"] in focus])})
    print(f"Wrote {len(rows)} pilot ranks to {out}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--metadata-report", type=Path, required=True)
    parser.add_argument("--global-encoder", choices=("clip", "siglip"), default="clip")
    parser.add_argument("--cached-crops", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    run(args.scores, args.regions, args.metadata_report, args.out, args.global_encoder, args.cached_crops)


if __name__ == "__main__":
    main()
