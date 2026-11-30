"""Benchmark staged KIS on one set of labeled Castle5000 frames."""

import argparse
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps

from castle.config import load_config
from castle.index import SearchIndex, atomic_json, build
from castle.model import ClipEncoder
from castle.siglip2 import SiglipTextEncoder, aligned_image_vectors, check_text_parity


def benchmark(cases, source, mode, rank_query, *, review_top=0):
    rows = []
    for case in cases:
        for level, query in enumerate(case["queries"]):
            start = time.perf_counter()
            ranked = rank_query(query, mode)
            rank = next(i for i, item in enumerate(ranked, 1) if item in case["relevant"])
            row = {"id": case["id"], "split": case["split"], "second": level * 30,
                   "rank": rank, "ms": round((time.perf_counter() - start) * 1000, 2)}
            if review_top and level == 3:
                row["candidates"] = ranked[:review_top]
            rows.append(row)
    summary = {}
    for split in sorted({row["split"] for row in rows}):
        selected = [row for row in rows if row["split"] == split]
        levels = {}
        for second in (0, 30, 60, 90):
            level = [row for row in selected if row["second"] == second]
            levels[second] = {"n": len(level), **{f"hit@{k}": sum(row["rank"] <= k for row in level)
                                                for k in (1, 5, 10, 24)}}
        summary[split] = {
            "p95_ms": round(float(np.percentile([row["ms"] for row in selected], 95)), 2),
            "levels": levels,
        }
    return {"source": source, "mode": mode, "summary": summary, "rows": rows}


def local_ranker(index):
    def rank(query, mode):
        results = index.search(query, k=len(index.records), mode=mode)
        return [result["item_name"] for result in results]
    return rank


def ensemble_ranker(index, siglip):
    ids = [record["item_name"] for record in index.records]
    lookup = {item: i for i, item in enumerate(ids)}
    clip = local_ranker(index)
    reciprocal = 1.0 / (60 + np.arange(1, len(ids) + 1))

    def rank(query, mode):
        fused = np.zeros(len(ids), dtype=np.float64)
        for get_rank in (clip, siglip):
            positions = [lookup[item] for item in get_rank(query, "clip")]
            fused[positions] += reciprocal
        metadata = index.metadata_matcher.match(query)
        matched = np.flatnonzero(metadata > 0)
        order = matched[np.argsort(-metadata[matched], kind="stable")]
        if len(order):
            # Equal lexical scores share a rank. Frames with zero match get no lexical vote.
            scores = metadata[order]
            ranks = np.maximum.accumulate(np.where(np.r_[True, scores[1:] != scores[:-1]],
                                                   np.arange(len(order)), 0))
            fused[order] += reciprocal[ranks]
        return [ids[i] for i in np.argsort(-fused, kind="stable")]

    return rank


def overlap_ranker(index, *, rebuild):
    records = index.records
    ids = [record["item_name"] for record in records]
    generation = index.stats["generation"]
    path = index.cfg.artifacts_dir / f"kis_two_crops_{generation}.npz"
    if rebuild:
        index.query_vector("a kitchen")
        vectors = []
        for start in range(0, len(records), 8):
            frames = records[start:start + 8]
            crops = []
            for record in frames:
                with Image.open(index.cfg.data_dir / record["path"]) as original:
                    with ImageOps.exif_transpose(original).convert("RGB") as image:
                        w, h = image.size
                        if not h <= w <= 2 * h:
                            raise ValueError(f"Two horizontal square crops cannot cover {record['path']}")
                        crops.extend([image.crop((0, 0, h, h)), image.crop((w - h, 0, w, h))])
            try:
                features = index.encoder.images(crops)
                vectors.append(features.reshape(len(frames), 2, -1))
            finally:
                for crop in crops:
                    crop.close()
            if start % 800 == 0:
                print(f"Overlap crops: {start + len(frames)}/{len(records)} frames", flush=True)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as destination:
            np.savez(destination, ids=np.asarray(ids), vectors=np.concatenate(vectors))
        temporary.replace(path)

    with np.load(path, allow_pickle=False) as archive:
        matrix = archive["vectors"]
        if archive["ids"].tolist() != ids or matrix.shape != (len(ids), 2, index.matrix.shape[1]):
            raise ValueError("Crop cache must cover exactly the active index")
    if not np.isfinite(matrix).all():
        raise ValueError("Invalid overlap crop vectors")

    def rank(query, mode):
        scores = (matrix @ index.query_vector(query)).max(axis=1)
        if mode == "hybrid":
            scores += index.metadata_matcher.bonus(query, scores, index.cfg.metadata_weight)
        return [ids[i] for i in np.argsort(-scores, kind="stable")]

    return rank


def siglip_scorer(cfg, index, directory, *, text_weights=None, device=None, tokenizer_path=None):
    vectors = aligned_image_vectors(directory, index.records)
    model_cfg = replace(cfg, model_name=SiglipTextEncoder.model_name, pretrained="webli",
                        image_resize_mode=None, device=device or cfg.device)
    if text_weights:
        import torch

        target = model_cfg.device
        if target == "auto":
            target = "cuda" if torch.cuda.is_available() else "cpu"
        encoder = SiglipTextEncoder(text_weights, target, tokenizer_path)
    else:
        encoder = ClipEncoder(model_cfg)
    text_vector = lru_cache(maxsize=128)(encoder.text)
    check_text_parity(directory, text_vector, vectors.shape[1])

    def score(query):
        return vectors @ text_vector(query)

    return score


def siglip_ranker(cfg, index, directory, *, text_weights=None, device=None, tokenizer_path=None):
    score = siglip_scorer(cfg, index, directory, text_weights=text_weights, device=device,
                          tokenizer_path=tokenizer_path)
    ids = [r["item_name"] for r in index.records]

    def rank(query, mode):
        scores = score(query)
        if mode == "hybrid":
            scores += index.metadata_matcher.bonus(query, scores, cfg.metadata_weight)
        return [ids[i] for i in np.argsort(-scores, kind="stable")]

    return rank


def explore_shortlist(cases, index):
    rows = []
    ids = [record["item_name"] for record in index.records]
    for case in cases:
        query, details = case["queries"][2], case["details_at_60"]
        clip = index.matrix @ index.query_vector(query)
        detail_scores = np.mean([index.matrix @ index.query_vector(phrase) for phrase in details], axis=0)
        combined = 0.5 * (clip + detail_scores)
        ranks = {}
        for label, visual, phrases in (("baseline", clip, ()), ("metadata_details", clip, details),
                                       ("clip_and_metadata_details", combined, details)):
            scores = visual + index.metadata_matcher.bonus(query, visual, index.cfg.metadata_weight, phrases)
            order = np.argsort(-scores, kind="stable")
            ranks[label] = next(rank for rank, i in enumerate(order, 1) if ids[i] in case["relevant"])

        shortlist = index.search(query, k=100, mode="hybrid")
        diverse = []
        for item in shortlist:
            if any(item["batch"] == other["batch"] and item["hour"] == other["hour"]
                   and item["frame"] is not None and other["frame"] is not None
                   and abs(item["frame"] - other["frame"]) <= 12 for other in diverse):
                continue
            diverse.append(item)
            if len(diverse) == 8:
                break
        rows.append({"id": case["id"], "split": case["split"], "ranks": ranks,
                     "top8": any(item["item_name"] in case["relevant"] for item in shortlist[:8]),
                     "diverse_top8": any(item["item_name"] in case["relevant"] for item in diverse)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("evaluation/kis_staged.jsonl"))
    parser.add_argument("--build-letterbox", action="store_true")
    parser.add_argument("--siglip-index-dir", type=Path)
    parser.add_argument("--siglip-text-weights", type=Path)
    parser.add_argument("--siglip-tokenizer", type=Path, help="Local HF tokenizer directory or SentencePiece model")
    parser.add_argument("--siglip-device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--explore-shortlist", action="store_true")
    parser.add_argument("--ensemble", action="store_true", help="Evaluate equal-weight CLIP, SigLIP and BM25 RRF")
    parser.add_argument("--review-top", type=int, default=0, help="Keep this many ranked IDs at 90 seconds")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overlap-crops", action="store_true", help="Use a saved two-crop index")
    parser.add_argument("--build-overlap-crops", action="store_true", help="Build a two-crop index and evaluate it")
    args = parser.parse_args()
    if args.siglip_text_weights and not args.siglip_index_dir:
        parser.error("--siglip-text-weights requires --siglip-index-dir")
    if args.siglip_tokenizer and not args.siglip_text_weights:
        parser.error("--siglip-tokenizer requires --siglip-text-weights")
    if args.ensemble and not args.siglip_index_dir:
        parser.error("--ensemble requires --siglip-index-dir")
    if args.review_top < 0:
        parser.error("--review-top must be non-negative")
    cfg = replace(load_config(), filter_test_cards=False)
    baseline = SearchIndex(cfg)
    if baseline.metadata_matcher is None:
        raise ValueError(f"BM25 needed for this comparison: {baseline.metadata_error}")
    cases = [json.loads(row) for row in args.cases.read_text(encoding="utf-8").splitlines() if row.strip()]
    known = {record["item_name"] for record in baseline.records}
    if not cases or len({case["id"] for case in cases}) != len(cases) or not {
        case["split"] for case in cases
    } <= {"dev", "holdout"}:
        raise ValueError("Benchmark needs unique events labeled dev or holdout.")
    for case in cases:
        if len(case["queries"]) != 4 or not set(case["relevant"]) or not set(case["relevant"]) <= known:
            raise ValueError(f"Invalid queries or image labels: {case['id']}")

    padded_cfg = replace(cfg, artifacts_dir=cfg.artifacts_dir / "benchmark_kis_letterbox",
                         image_resize_mode="longest")
    if args.build_letterbox:
        build(padded_cfg)
    variants = [("center_crop", baseline)]
    if (padded_cfg.artifacts_dir / "CURRENT.json").is_file():
        padded = SearchIndex(padded_cfg)
        if {record["item_name"] for record in padded.records} != known or padded.metadata_matcher is None:
            raise ValueError("Letterbox benchmark must use the same images and metadata.")
        variants.append(("letterbox", padded))

    report = {}
    for name, index in variants:
        index.query_vector("a kitchen")
        for mode in ("clip", "hybrid"):
            report[f"{name}_{mode}"] = benchmark(cases, index.stats["generation"], mode, local_ranker(index),
                                                 review_top=args.review_top)
    if args.overlap_crops or args.build_overlap_crops:
        rank = overlap_ranker(baseline, rebuild=args.build_overlap_crops)
        for mode in ("clip", "hybrid"):
            report[f"overlap_{mode}"] = benchmark(cases, baseline.stats["generation"], mode, rank,
                                                  review_top=args.review_top)
    if args.explore_shortlist:
        atomic_json(cfg.artifacts_dir / "kis_staged_shortlist.json", explore_shortlist(cases, baseline))
    if args.siglip_index_dir:
        import torch

        for _, index in variants:
            index.encoder = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        rank = siglip_ranker(cfg, baseline, args.siglip_index_dir,
                             text_weights=args.siglip_text_weights, device=args.siglip_device,
                             tokenizer_path=args.siglip_tokenizer)
        for mode in ("clip", "hybrid"):
            report[f"siglip2_{mode}"] = benchmark(cases, str(args.siglip_index_dir), mode, rank,
                                                 review_top=args.review_top)
        if args.ensemble:
            report["ensemble_rrf"] = benchmark(cases, "clip+siglip2+bm25", "rrf60", ensemble_ranker(baseline, rank),
                                               review_top=args.review_top)
    path = args.output or cfg.artifacts_dir / "kis_staged_benchmark.json"
    atomic_json(path, report)
    print(json.dumps({name: run["summary"] for name, run in report.items()}, indent=2))


if __name__ == "__main__":
    main()
