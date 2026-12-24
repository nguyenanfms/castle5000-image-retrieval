"""Merge Kaggle metadata shards into data/image-metadata (validated against backend/app/image_metadata.py).

Usage: python tools/merge_metadata.py [--inputs output/metadata] [--out data/image-metadata]
Invalid or missing records are listed so they can be re-run; they never stop the merge.
"""
import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.image_metadata import NORMALIZATION, SCHEMA, frame_time, normalize_metadata  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, default=ROOT / "output" / "metadata")
    parser.add_argument("--ids", type=Path, default=ROOT / "data" / "ids.json")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "image-metadata")
    # Only one model's records are merged so the store reads as if one model wrote it.
    parser.add_argument("--model", default="gemini-3.1-flash-lite", help="empty = every model")
    args = parser.parse_args()
    ids = json.loads(args.ids.read_text(encoding="utf-8"))
    known = set(ids)
    good, bad, model_of = {}, {}, {}
    for path in sorted(args.inputs.glob("metadata_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            image_id = row.get("image_id")
            if image_id not in known:
                continue
            if args.model and row.get("model") != args.model:
                continue
            try:
                # Several models wrote the shards; one vocabulary for all of them.
                good[image_id] = normalize_metadata(row["metadata"])
                model_of[image_id] = row.get("model", "unknown")
                bad.pop(image_id, None)
            except (KeyError, ValidationError) as exc:
                if image_id not in good:
                    bad[image_id] = type(exc).__name__ if isinstance(exc, KeyError) else row.get("error", "schema")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "metadata.jsonl").open("w", encoding="utf-8") as handle:
        for image_id in ids:
            if image_id in good:
                # Capture time comes from the file name, not from the VLM.
                record = {"image_id": image_id, "time": frame_time(image_id), "metadata": good[image_id]}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    missing = [i for i in ids if i not in good]
    models = collections.Counter(model_of[i] for i in good)
    manifest = {"schema": SCHEMA, "normalization": NORMALIZATION, "models": dict(models.most_common()),
                "num_images": len(good), "missing": len(missing),
                "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(), "complete": not missing}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (args.out / "missing.json").write_text(json.dumps({"missing": missing, "invalid": bad}, indent=1), encoding="utf-8")
    print(json.dumps(manifest, indent=1), f"\ninvalid: {len(bad)}  (see {args.out / 'missing.json'})")


if __name__ == "__main__":
    main()
