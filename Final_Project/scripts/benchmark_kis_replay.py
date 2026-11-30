"""Compare same-hint retrieval and a fixed-size KIS grid across hints."""

import argparse
from bisect import bisect_left
import hashlib
import json
from pathlib import Path

import numpy as np

from castle.config import load_config
from castle.index import SearchIndex, atomic_json
from scripts.benchmark_kis import siglip_scorer
from scripts.benchmark_kis_sequences import (BASELINE, SIGLIP, SECONDS, load_cases, min_rank_order,
                                             rank_positions, score_order, unit, zscore)


DEPTH = 200
LEVELS = (1, 5, 20, 24, 48, 100, DEPTH)
GRID_SIZES = (20, 24, 48)
QUOTAS = {20: 5, 24: 6, 48: 12}
DRAWS = 10_000
SEED = 314


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hybrid(dense, match, weight):
    return dense + (weight * float(dense.std()) * match).astype(dense.dtype)


def best_rank(order, targets):
    return next((i for i, item in enumerate(order, 1) if item in targets), None)


def export_scores(out, assets, device, review):
    import torch

    cfg = load_config()
    index = SearchIndex(cfg)
    if index.metadata_matcher is None or not cfg.filter_test_cards:
        raise ValueError("This comparison requires BM25 and the live test_card filter.")
    generation = index.stats["generation"]
    old = read_json(cfg.artifacts_dir / "kis_sequences_benchmark.json")
    if old["generation"] != generation:
        raise ValueError("Index generation differs from the historical ranks.")
    history = {(row["case_id"], row["second"]): row for row in old["rows"]}
    cases = load_cases(index, review)
    records = [{field: record[field] for field in ("key", "item_name", "filename")}
               for record in index.records]
    for field in ("key", "item_name", "filename"):
        values = [record[field] for record in records]
        if len(set(values)) != len(values) or not all(values):
            raise ValueError(f"Image identity {field} must be nonempty and unique.")
    eligible = np.array([record["filename"] not in index.hidden_filenames for record in records])
    windows_file = review.with_name("kis_neighborhood_candidates.json")
    windows = read_json(windows_file)
    positions = {record["filename"]: i for i, record in enumerate(records)}
    manifest_cases = []
    queries = []
    for case in cases:
        targets = case["targets"].tolist()
        if not all(eligible[targets]):
            raise ValueError(f"Reviewed target removed by test_card filter: {case['id']}")
        manifest_cases.append({**{field: case[field] for field in ("id", "case_set", "split", "queries")},
                               "targets": targets, "reviewed_window": [positions[f] for f in windows[case["id"]]]})
        queries.extend(case["queries"])

    print(f"CLIP + BM25: {len(queries)} hints, {eligible.sum()} eligible images.", flush=True)
    clip = np.stack([index.matrix @ unit(index.query_vector(q)) for q in queries])
    matches = np.stack([index.metadata_matcher.match(q) for q in queries])
    index.encoder = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Encoding the same hints with the cached SigLIP 2 text tower.", flush=True)
    score = siglip_scorer(cfg, index, assets, text_weights=assets / "siglip2-so400m-384-text.safetensors",
                          tokenizer_path=assets / "gemma_tokenizer.model", device=device)
    siglip = np.stack([score(q) for q in queries])
    if not all(np.isfinite(array).all() for array in (clip, siglip, matches)):
        raise ValueError("Encoder or metadata scores are not finite.")

    i = 0
    for case in manifest_cases:
        targets = case["targets"]
        for second, query in zip(SECONDS, case["queries"], strict=True):
            previous = history[case["id"], second]
            clip_order, siglip_order = [score_order(hybrid(channel[i], matches[i], cfg.metadata_weight))
                                       for channel in (clip, siglip)]
            ranks = {BASELINE: clip_order, SIGLIP: siglip_order,
                     "encoder_min_rank": min_rank_order((clip_order, siglip_order))}
            if previous["query"] != query or any(
                    int(rank_positions(order)[targets].min()) != previous[method] for method, order in ranks.items()):
                raise ValueError(f"Historical ranking differs for {case['id']} at {second}s.")
            i += 1
    if i != len(history):
        raise ValueError("Historical report and current case set differ in size.")

    np.savez_compressed(out / "scores.npz", clip=clip, siglip=siglip, bm25_match=matches)
    atomic_json(out / "manifest.json", {
        "schema_version": 1, "generation": generation, "records": records,
        "hidden_test_cards": sorted(index.hidden_filenames), "cases": manifest_cases,
        "historical_hints_verified": i, "metadata_weight": cfg.metadata_weight,
        "clip_model": index.cfg.model_id, "siglip_model": "ViT-SO400M-16-SigLIP2-384/webli",
        "label_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                         for file in (review, windows_file)},
    })
    print(f"Verified all {i} historical hints for CLIP, SigLIP 2 and min-rank before filtering.", flush=True)


def same_hint(clip, siglip, match, eligible, weight):
    clip_hybrid, siglip_hybrid = (hybrid(channel, match, weight) for channel in (clip, siglip))
    positions = [score_order(scores[eligible]) for scores in (clip_hybrid, siglip_hybrid)]
    clip_order, siglip_order = (eligible[order] for order in positions)
    pool = np.union1d(clip_order[:DEPTH], siglip_order[:DEPTH])
    # Min-rank uses complete eligible ranks, including the second rank when breaking ties.
    minimum = eligible[min_rank_order(positions)]
    dense_fusion = 0.5 * (zscore(clip) + zscore(siglip))
    fused = hybrid(dense_fusion, match, weight)
    return pool, {
        "clip": clip_order[:DEPTH], "siglip2": siglip_order[:DEPTH],
        "min_rank": minimum[:DEPTH], "score_fusion": pool[score_order(fused[pool])][:DEPTH],
    }, {"clip": clip_hybrid, "siglip2": siglip_hybrid}


def replay_grids(orders, size):
    previous = []
    best_rank_seen = {}
    for order in orders:
        current = order[:size]
        current_ranks = {item: rank for rank, item in enumerate(order, 1)}
        for item, rank in current_ranks.items():
            best_rank_seen[item] = min(rank, best_rank_seen.get(item, rank))
        pooled = sorted(best_rank_seen, key=lambda item: (
            best_rank_seen[item], current_ranks.get(item, len(order) + 1), item))[:size]
        reserved = previous[:QUOTAS[size]]
        reserved_set = set(reserved)
        fresh = [item for item in order if item not in reserved_set][:size - len(reserved)]
        previous = fresh + reserved
        yield {"current": current, "pooled": pooled, "quota": previous}


def budget_view(grid, seen, allowance):
    """Replay a top-down viewer with a cumulative cap on distinct images."""
    new = [item for item in grid if item not in seen][:max(0, allowance - len(seen))]
    seen.update(new)
    return new


def a1_stats(rows):
    stats = {}
    for label in (*map(str, SECONDS), "all"):
        level = [row for row in rows if label == "all" or str(row["second"]) == label]
        methods = {}
        pool_hits = sum(row["pool_has_target"] for row in level)
        case_ids = list(dict.fromkeys(row["case_id"] for row in level))
        draw = np.random.default_rng(SEED).integers(len(case_ids), size=(DRAWS, len(case_ids)))
        reference = np.array([rank is not None and rank <= 24 for rank in
                              (row["ranks"]["clip"] for row in level)]).reshape(len(case_ids), -1)
        for method in ("clip", "siglip2", "min_rank", "score_fusion"):
            ranks = [row["ranks"][method] for row in level]
            found = sorted(rank for rank in ranks if rank is not None)
            mid = len(ranks) // 2
            target_median = found[mid] if len(ranks) % 2 and len(found) > mid else None
            if not len(ranks) % 2 and mid and len(found) > mid:
                target_median = (found[mid - 1] + found[mid]) / 2
            methods[method] = {
                "hits": {k: bisect_left(found, k + 1) for k in LEVELS},
                "mrr_at_200": sum(1 / rank for rank in found) / len(level),
                "median_rank": target_median,
                "reviewed_window_fraction_at_24": (
                    sum(row["reviewed_at_24"][method] for row in level) / (24 * len(level))),
                "hit24_given_pool": bisect_left(found, 25) / pool_hits if pool_hits else None,
            }
            if method != "clip":
                hit = np.array([rank is not None and rank <= 24 for rank in ranks]).reshape(len(case_ids), -1)
                if label != "all":
                    methods[method]["vs_clip_hit24"] = compare_hits(reference[:, 0], hit[:, 0], case_ids, draw)
                else:
                    differences = (hit.astype(int) - reference.astype(int)).mean(axis=1)
                    limits = np.quantile(differences[draw].mean(axis=1), [0.025, 0.975])
                    methods[method]["vs_clip_hit24"] = {
                        "delta_pp": round(float(differences.mean()) * 100, 2),
                        "ci95_pp": [round(float(limit) * 100, 2) for limit in limits],
                    }
        stats[label] = {"hints": len(level), "pool_hits": pool_hits, "methods": methods}
    return stats


def compare_hits(baseline, experiment, ids, draw):
    delta = experiment.astype(int) - baseline.astype(int)
    lower, upper = np.quantile(delta[draw].mean(axis=1), [0.025, 0.975])
    return {"delta": int(delta.sum()), "ci95_pp": [round(float(value) * 100, 2) for value in (lower, upper)],
            "gained": [case for case, value in zip(ids, delta, strict=True) if value > 0],
            "lost": [case for case, value in zip(ids, delta, strict=True) if value < 0]}


def a2_stats(grids, ids, bases=("clip", "siglip2")):
    result = {}
    draw = np.random.default_rng(SEED).integers(len(ids), size=(DRAWS, len(ids)))
    for size in GRID_SIZES:
        for base in bases:
            sub = [grid for grid in grids if grid["size"] == size and grid["base"] == base]
            scores = {}
            for method in ("current", "pooled", "quota"):
                stages = [[row["rank"] is not None for row in group["methods"][method]] for group in sub]
                hit = np.array(stages)
                budget = np.array([[row["budget_hit"] for row in group["methods"][method]] for group in sub])
                unique = [len({item for row in group["methods"][method] for item in row["grid"]}) for group in sub]
                first = {str(t): sum(next((i for i, value in enumerate(hits) if value), -1) == j
                                      for hits in stages) for j, t in enumerate(SECONDS)}
                scores[method] = {"hits": hit.sum(axis=0).tolist(), "first_hit": first, "any_hit": int(hit.any(1).sum()),
                                  "any_hit_with_total_budget": int(budget.any(1).sum()),
                                  "mean_distinct": round(float(np.mean(unique)), 2),
                                  "mean_repeated_slots": round(float(size * len(SECONDS) - np.mean(unique)), 2)}
                if method == "current":
                    reference = hit
                    reference_budget = budget
                else:
                    scores[method]["vs_current"] = {
                        **{str(t): compare_hits(reference[:, j], hit[:, j], ids, draw) for j, t in enumerate(SECONDS)},
                        "any": compare_hits(reference.any(1), hit.any(1), ids, draw),
                        "total_budget": compare_hits(reference_budget.any(1), budget.any(1), ids, draw),
                    }
            result[f"{base}_{size}"] = scores
    return result


def run_replay(source, out):
    manifest = read_json(source / "manifest.json")
    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported score manifest.")
    records = manifest["records"]
    cases = manifest["cases"]
    hidden = set(manifest["hidden_test_cards"])
    eligible = np.array([i for i, record in enumerate(records) if record["filename"] not in hidden])
    with np.load(source / "scores.npz", allow_pickle=False) as archive:
        clip, siglip, match = (archive[name] for name in ("clip", "siglip", "bm25_match"))
    if any(array.shape != (len(cases) * len(SECONDS), len(records)) for array in (clip, siglip, match)):
        raise ValueError("Score matrix and manifest disagree.")

    rows, grids = [], []
    i = 0
    with (out / "top200.jsonl").open("w", encoding="utf-8") as stream:
        for case in cases:
            targets, reviewed = set(case["targets"]), set(case["reviewed_window"])
            base_orders = {"clip": [], "siglip2": []}
            for second, query in zip(SECONDS, case["queries"], strict=True):
                pool, orders, scores = same_hint(clip[i], siglip[i], match[i], eligible, manifest["metadata_weight"])
                rank = {method: best_rank(order, targets) for method, order in orders.items()}
                case_row = {"case_id": case["id"], "cohort": case["case_set"], "split": case["split"],
                            "second": second, "ranks": rank, "pool_has_target": any(item in targets for item in pool),
                            "pool_size": len(pool), "reviewed_at_24": {
                                method: sum(item in reviewed for item in order[:24]) for method, order in orders.items()}}
                rows.append(case_row)
                stream.write(json.dumps({**case_row, "query": query, "channels": {
                    name: [{"id": records[item]["item_name"], "rank": j, "score": float(scores[name][item])}
                           for j, item in enumerate(orders[name], 1)] for name in scores}}) + "\n")
                for name in base_orders:
                    base_orders[name].append(orders[name].tolist())
                i += 1
            for base, orders in base_orders.items():
                for size in GRID_SIZES:
                    group = {"case_id": case["id"], "base": base, "size": size, "methods": {}}
                    source_hint = {}
                    viewed = {"current": set(), "pooled": set(), "quota": set()}
                    for stage, (second, order, policies) in enumerate(
                            zip(SECONDS, orders, replay_grids(orders, size), strict=True), 1):
                        base_rank = {item: j for j, item in enumerate(order, 1)}
                        for policy, grid in policies.items():
                            new = budget_view(grid, viewed[policy], stage * size // len(SECONDS))
                            for item in grid:
                                source_hint.setdefault((policy, item), second)
                            group["methods"].setdefault(policy, []).append({
                                "second": second, "rank": best_rank(grid, targets), "grid": grid,
                                "first_grid_second": [source_hint[policy, item] for item in grid],
                                "base_rank": [base_rank.get(item) for item in grid],
                                "budget_viewed_new": new, "budget_hit": any(item in targets for item in new),
                            })
                    grids.append(group)

    groups = {"all": {case["id"] for case in cases}}
    for field in ("case_set", "split"):
        for case in cases:
            groups.setdefault(case[field], set()).add(case["id"])
    summary = {label: {
        "cases": len(ids),
        "same_hint": a1_stats([row for row in rows if row["case_id"] in ids]),
        "replay": a2_stats([row for row in grids if row["case_id"] in ids],
                           [case["id"] for case in cases if case["id"] in ids]),
    } for label, ids in groups.items()}
    atomic_json(out / "report.json", {
        "score_manifest": str((source / "manifest.json").resolve()),
        "generation": manifest["generation"], "indexed": len(records), "eligible": len(eligible),
        "hidden_test_cards": len(hidden), "bootstrap_draws": DRAWS, "seed": SEED,
        "rows": rows, "grid_rows_using_manifest_indices": grids, "summary": summary,
    })
    print(f"Wrote {len(rows)} ranked hints and {len(grids)} fixed-size grid replays to {out}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--siglip-assets", type=Path, help="Export scores using a cached local SigLIP 2 checkpoint.")
    source.add_argument("--scores", type=Path, help="Replay a previous export entirely on CPU.")
    parser.add_argument("--review", type=Path, default=Path("evaluation/kis_neighborhoods.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", type=Path, required=True, help="New directory for this run.")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    if args.siglip_assets:
        export_scores(args.out, args.siglip_assets, args.device, args.review)
    run_replay(args.scores or args.out, args.out)


if __name__ == "__main__":
    main()
