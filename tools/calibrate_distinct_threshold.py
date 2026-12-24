"""Calibrate QA_DISTINCT_SIMILARITY_THRESHOLD without identity labels.

Pseudo labels come from the corpus itself:
  * different people: two Grounding DINO person boxes in the same image;
  * same person: boxes linked across frames taken 1-5 s apart (filename = hour_second)
    whose positions overlap, chained into tracks that span tens of seconds.

The grouping is then simulated exactly as QA does it (same detector, crops, CLIP
model and estimate_distinct_people) on frames sampled sparsely from each run, and
the threshold whose estimated count best matches the number of tracks is reported.

Filename timing is used only here, offline, to build pseudo labels. QA itself never
infers order from filenames. Tracks stay within one short run, so appearance changes
across hours are not covered; treat the result as an upper bound for t.

Usage: python tools/calibrate_distinct_threshold.py [--runs 8] [--frames 16]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.qa_evidence import EvidenceLoader  # noqa: E402
from backend.app.qa_people import estimate_distinct_people, prepare_object_crops  # noqa: E402
from backend.app.qa_reasoning import Observation  # noqa: E402
from backend.app.regions import iou  # noqa: E402
from backend.app.schemas import QARegion  # noqa: E402
from backend.app.search_conditions import DETECTION_SCORE, distinct_detections  # noqa: E402

DATA = ROOT / "runtime-data"
OUT = ROOT / "output" / "calibration"
MODEL_DIR = ROOT / ".cache/huggingface/hub/models--IDEA-Research--grounding-dino-tiny/snapshots/a2bb814dd30d776dcf7e30523b00659f4f141c71"
WEIGHTS = ROOT / "runtime" / "open_clip_model.safetensors"


def frame_runs(ids, max_gap, min_len):
    """Maximal sequences of frames in one hour with gaps of at most max_gap seconds."""
    by_hour = collections.defaultdict(list)
    for image_id in ids:
        hour, second = Path(image_id).stem.split("_")
        by_hour[hour].append((int(second), image_id))
    runs = []
    for hour in sorted(by_hour):
        frames = sorted(by_hour[hour])
        current = [frames[0]]
        for previous, item in zip(frames, frames[1:]):
            if item[0] - previous[0] <= max_gap:
                current.append(item)
            else:
                if len(current) >= min_len:
                    runs.append((hour, current))
                current = [item]
        if len(current) >= min_len:
            runs.append((hour, current))
    return runs


def pick_runs(runs, count, frames):
    """Longest runs first, spread across hours (round-robin), at most `count` runs."""
    by_hour = collections.defaultdict(list)
    for hour, run in sorted(runs, key=lambda item: -len(item[1])):
        by_hour[hour].append(run)
    chosen = []
    while len(chosen) < count and any(by_hour.values()):
        for hour in sorted(by_hour, key=lambda h: -len(by_hour[h][0]) if by_hour[h] else 0):
            if by_hour[hour] and len(chosen) < count:
                chosen.append((hour, by_hour[hour].pop(0)[:frames]))
    return chosen


def detect(ids, cache_path, threads):
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    missing = [i for i in ids if i not in cache]
    if missing:
        from backend.app.ondemand_detector import OnDemandDetector
        detector = OnDemandDetector(DATA / "images", MODEL_DIR, threads=threads)
        started = time.monotonic()
        for n, image_id in enumerate(missing, 1):
            rows = detector._detect(DATA / "images" / image_id, "person")
            cache[image_id] = [r for r in distinct_detections(
                [r for r in rows if r["score"] >= DETECTION_SCORE])][:40]
            if n % 10 == 0 or n == len(missing):
                print(f"  detected {n}/{len(missing)} ({time.monotonic() - started:.0f}s)", flush=True)
                cache_path.write_text(json.dumps(cache))
    return {i: cache[i] for i in ids}


def link_tracks(run, detections, min_iou):
    """Greedy mutual matching of boxes between consecutive frames into track ids."""
    track_of = {}
    next_track = 0
    previous = None
    for _, image_id in run:
        boxes = detections[image_id]
        assigned = {}
        if previous is not None:
            prev_id, prev_boxes = previous
            pairs = sorted(((iou(a["box"], b["box"]), i, j) for i, a in enumerate(prev_boxes)
                            for j, b in enumerate(boxes)), reverse=True)
            used_prev, used_cur = set(), set()
            for overlap, i, j in pairs:
                if overlap < min_iou:
                    break
                if i in used_prev or j in used_cur:
                    continue
                used_prev.add(i); used_cur.add(j)
                assigned[j] = track_of[(prev_id, i)]
        for j in range(len(boxes)):
            if j not in assigned:
                assigned[j] = next_track
                next_track += 1
            track_of[(image_id, j)] = assigned[j]
        previous = (image_id, boxes)
    return track_of


def observations_for(ids, detections):
    return [Observation(image_id=i, context_match="yes", observation="",
                        count_visibility="partial",
                        regions=[QARegion(label=f"D{k + 1}", box=row["box"]) for k, row in enumerate(detections[i])])
            for i in ids]


def encode_crops(observations, loader, model, preprocess, torch):
    evidence = {o.image_id: loader.load_for_image(o.image_id, "", o.image_id, None, False).items[0]
                for o in observations}
    keys, crops = prepare_object_crops(observations, evidence, max_people=10_000)
    vectors = []
    with torch.no_grad():
        for start in range(0, len(crops), 32):
            batch = torch.stack([preprocess(c) for c in crops[start:start + 32]])
            feats = model.encode_image(batch)
            vectors.append((feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)).numpy())
    return dict(zip(keys, np.concatenate(vectors))) if vectors else {}


def auc(pos, neg):
    if not pos or not neg:
        return None
    scores = np.concatenate([pos, neg]); order = scores.argsort().argsort() + 1
    return float((order[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=8, help="runs (one per hour) to sample")
    parser.add_argument("--frames", type=int, default=16, help="frames per run")
    parser.add_argument("--max-gap", type=int, default=5, help="max seconds between linked frames")
    parser.add_argument("--min-len", type=int, default=6, help="minimum frames in a run")
    parser.add_argument("--min-iou", type=float, default=0.4, help="box overlap to link a person across frames")
    parser.add_argument("--sample-gap", type=int, default=8, help="min seconds between frames in a simulated question")
    parser.add_argument("--threads", type=int, default=0, help="Grounding DINO threads (0 = auto)")
    # The threshold belongs to one embedding model: recalibrate whenever EMBED_MODEL_NAME changes.
    parser.add_argument("--model", default=None, help="open_clip model (default: EMBED_MODEL_NAME from .env)")
    parser.add_argument("--pretrained", default=None, help="open_clip weights (default: EMBED_PRETRAINED from .env)")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    ids = json.loads((DATA / "ids.json").read_text())
    runs = pick_runs(frame_runs(ids, args.max_gap, min_len=args.min_len), args.runs, args.frames)
    run_ids = [image_id for _, run in runs for _, image_id in run]
    print(f"{len(runs)} runs, {len(run_ids)} frames", flush=True)

    detections = detect(run_ids, OUT / "person_detections.json", args.threads)

    import open_clip
    import torch
    torch.set_num_threads(max(1, args.threads or 8))
    from backend.app.config import Settings
    settings = Settings()
    name = args.model or settings.embed_model_name
    pretrained = args.pretrained or settings.embed_pretrained
    if name == "ViT-B-32" and WEIGHTS.exists():
        pretrained = str(WEIGHTS)
    print(f"crop model {name} / {pretrained}", flush=True)
    model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained)
    model.eval()
    loader = EvidenceLoader(DATA / "images", lambda _: True)
    observations = observations_for(run_ids, detections)
    vectors = encode_crops(observations, loader, model, preprocess, torch)
    print(f"encoded {len(vectors)} person crops", flush=True)

    positives = collections.defaultdict(list)
    negatives = []
    simulations = []
    for hour, run in runs:
        tracks = link_tracks(run, detections, args.min_iou)
        seconds = {image_id: second for second, image_id in run}
        members = collections.defaultdict(list)
        for (image_id, k), track in tracks.items():
            if (image_id, k) in vectors:
                members[track].append((image_id, k))
        for image_id in seconds:
            keys = [(image_id, k) for k in range(len(detections[image_id])) if (image_id, k) in vectors]
            negatives += [float(vectors[a] @ vectors[b]) for i, a in enumerate(keys) for b in keys[i + 1:]]
        for items in members.values():
            for i, a in enumerate(items):
                for b in items[i + 1:]:
                    span = abs(seconds[a[0]] - seconds[b[0]])
                    bucket = "<=5s" if span <= 5 else "6-20s" if span <= 20 else ">20s"
                    positives[bucket].append(float(vectors[a] @ vectors[b]))
        # A simulated question: frames at least sample_gap seconds apart, like top-k images.
        sample, last = [], None
        for second, image_id in run:
            if last is None or second - last >= args.sample_gap:
                sample.append(image_id); last = second
        if len(sample) < 2:
            continue
        truth = len({tracks[(i, k)] for i in sample for k in range(len(detections[i]))})
        lower = max(len(detections[i]) for i in sample)
        simulations.append(dict(hour=hour, frames=sample, truth=truth, lower_bound=lower))

    thresholds = [round(t, 2) for t in np.arange(0.50, 0.96, 0.01)]
    sim_obs = {o.image_id: o for o in observations}
    table = []
    for t in thresholds:
        errors, rel = [], []
        for sim in simulations:
            est = estimate_distinct_people([sim_obs[i] for i in sim["frames"]], None, t, crop_vectors=vectors)
            count = est["estimated_count"] if est else 0
            sim.setdefault("estimates", {})[t] = count
            errors.append(count - sim["truth"]); rel.append(abs(count - sim["truth"]) / max(1, sim["truth"]))
        table.append(dict(t=t, mean_error=float(np.mean(errors)), mean_abs_rel_error=float(np.mean(rel))))
    best = min(table, key=lambda row: (row["mean_abs_rel_error"], abs(row["mean_error"])))

    all_pos = [s for values in positives.values() for s in values]
    pct = lambda values: {p: round(float(np.percentile(values, p)), 3) for p in (5, 25, 50, 75, 95)} if values else None
    report = dict(
        model=name,
        runs=[dict(hour=h, frames=len(r)) for h, r in runs],
        pairs=dict(negatives_same_image=len(negatives), positives={k: len(v) for k, v in positives.items()}),
        cosine_percentiles=dict(different_people=pct(negatives), same_person=pct(all_pos),
                                **{f"same_person_{k}": pct(v) for k, v in positives.items()}),
        auc_same_vs_different=auc(all_pos, negatives),
        best_threshold=best,
        current_default={row["t"]: row for row in table}.get(0.85),
        simulations=[dict(hour=s["hour"], frames=len(s["frames"]), truth=s["truth"], lower_bound=s["lower_bound"],
                          at_best=s["estimates"][best["t"]], at_0_85=s["estimates"].get(0.85)) for s in simulations],
        table=table,
    )
    (OUT / f"distinct_threshold_report_{name}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "table"}, indent=1))
    print(f"report: {OUT / 'distinct_threshold_report.json'}")


if __name__ == "__main__":
    main()
