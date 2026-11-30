"""Replay SigLIP 2 and structured metadata on manually reviewed new KIS windows."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from castle.config import load_config
from castle.index import SearchIndex, atomic_json
from scripts.benchmark_kis_metadata import load_scorer
from scripts.benchmark_kis_replay import (DEPTH, DRAWS, GRID_SIZES, LEVELS, SEED, a2_stats, best_rank,
                                         budget_view, compare_hits, hybrid, replay_grids, score_order)
from scripts.benchmark_kis_sequences import SECONDS


def reread_cases(path, index):
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    images = {record["filename"]: i for i, record in enumerate(index.records)
              if record["filename"] not in index.hidden_filenames}
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Case IDs must be distinct")
    for case in cases:
        if (case["anchor"] not in case["targets"] or set(case["targets"]) & set(case["negatives"])
                or len(case["queries"]) != len(SECONDS)):
            raise ValueError(f"Invalid reviewed window: {case['id']}")
        case["positives"] = {images[name] for name in case["targets"]}
        case["controls"] = {images[name] for name in case["negatives"]}
    return cases


def measure_cases(index, scorer, cases):
    eligible = np.asarray([i for i, record in enumerate(index.records)
                           if record["filename"] not in index.hidden_filenames])
    rows = []
    grids = []
    for case in cases:
        all_orders = defaultdict(list)
        for second, query in zip(SECONDS, case["queries"], strict=True):
            start = perf_counter()
            vector = index.siglip_query_vector(query)
            dense = index.siglip2.matrix @ vector
            metadata = index.metadata_matcher.match(query)
            base = hybrid(dense, metadata, index.cfg.metadata_weight)
            baseline_ms = 1000 * (perf_counter() - start)
            start = perf_counter()
            fielded, same_person, holding, clauses = scorer.match(query, metadata)
            structured_ms = 1000 * (perf_counter() - start)
            order = eligible[score_order(base[eligible])]
            values = {
                name: hybrid(dense, value, index.cfg.metadata_weight)
                for name, value in (("fielded", fielded), ("same_person", same_person), ("ownership", holding))
            }
            orders = {"flat": order, **{name: eligible[score_order(value[eligible])] for name, value in values.items()}}
            fixed = np.sort(order[:DEPTH])
            expanded = np.union1d(fixed, eligible[score_order(holding[eligible])[:DEPTH]])
            orders["fixed_ownership"] = fixed[score_order(values["ownership"][fixed])]
            orders["expanded_ownership"] = expanded[score_order(values["ownership"][expanded])]
            rows.append({
                "case_id": case["id"], "second": second, "query": query, "clauses": len(clauses),
                "baseline_ms": baseline_ms, "structured_extra_ms": structured_ms,
                "rank": {name: best_rank(order, case["positives"]) for name, order in orders.items()},
                "negative_rank": {name: best_rank(order, case["controls"]) for name, order in orders.items()},
                "top24": {name: [index.records[i]["filename"] for i in order[:24]] for name, order in orders.items()},
            })
            for method in ("flat", "ownership"):
                all_orders[method].append(orders[method].tolist())
        for base, orders in all_orders.items():
            for size in GRID_SIZES:
                group = {"case_id": case["id"], "base": base, "size": size, "methods": defaultdict(list)}
                seen = {name: set() for name in ("current", "pooled", "quota")}
                for stage, policy in enumerate(replay_grids(orders, size), 1):
                    for name, grid in policy.items():
                        viewed = budget_view(grid, seen[name], stage * size // len(SECONDS))
                        group["methods"][name].append({"grid": grid, "rank": best_rank(grid, case["positives"]),
                                                     "budget_hit": bool(set(viewed) & case["positives"])})
                grids.append(group)
        print(f"{case['id']} scored across {len(SECONDS)} hints.", flush=True)
    return rows, grids


def summarize(rows, ids):
    summary = {}
    draw = np.random.default_rng(SEED).integers(len(ids), size=(DRAWS, len(ids)))
    for method in rows[0]["rank"]:
        stage_data = {}
        hit_by_stage = []
        for second in SECONDS:
            stage = [row for row in rows if row["second"] == second]
            ranks = np.asarray([row["rank"][method] or np.inf for row in stage])
            flat = np.asarray([row["rank"]["flat"] or np.inf for row in stage])
            hit_by_stage.append(ranks <= 24)
            compared = [(row["rank"][method], row["negative_rank"][method]) for row in stage
                        if row["rank"][method] is not None and row["negative_rank"][method] is not None]
            stage_data[second] = {"hits": {k: int((ranks <= k).sum()) for k in LEVELS},
                                  "vs_flat": {k: compare_hits(flat <= k, ranks <= k, ids, draw)
                                              for k in (24, 100, 200)},
                                  "positive_before_reviewed_negative": sum(a < b for a, b in compared),
                                  "pairs_with_both_ranked": len(compared)}
        any_hit = np.any(hit_by_stage, axis=0)
        if method == "flat":
            reference = any_hit
        summary[method] = {"by_stage": stage_data, "ever_top24": int(any_hit.sum()),
                           "by_30_top24": int(np.any(hit_by_stage[:2], axis=0).sum()),
                           "ever_vs_flat": compare_hits(reference, any_hit, ids, draw)}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("evaluation/kis_new_windows_20261130.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    index = SearchIndex(load_config())
    index.load_siglip2()
    cases = reread_cases(args.cases, index)
    scorer, audit = load_scorer(index)
    start = perf_counter()
    index.siglip_query_vector("a kitchen")
    cold_ms = 1000 * (perf_counter() - start)
    rows, grids = measure_cases(index, scorer, cases)
    ids = [case["id"] for case in cases]
    report = {"generation": index.stats["generation"], "siglip_generation": index.siglip2.generation,
              "case_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
              "indexed": len(index.records), "eligible": len(index.records) - len(index.hidden_filenames),
              "labels": "Single-reviewer image anchors and limited neighbor windows, written before ranking",
              "cases": len(cases), "cold_siglip_ms": cold_ms, "audit": audit,
              "siglip_and_flat_ms_p50_p95": np.percentile([row["baseline_ms"] for row in rows], [50, 95]).tolist(),
              "structured_extra_ms_p50_p95": np.percentile([row["structured_extra_ms"] for row in rows], [50, 95]).tolist(),
              "summary": summarize(rows, ids), "grids": a2_stats(grids, ids, bases=("flat", "ownership")),
              "rows": rows}
    atomic_json(args.out, report)


if __name__ == "__main__":
    main()
