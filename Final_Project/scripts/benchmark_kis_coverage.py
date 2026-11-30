"""Measure KIS retrieval coverage and hour voting on the reviewed frame windows."""

import json
from collections import Counter
from dataclasses import replace
from itertools import groupby
from pathlib import Path

from castle.config import load_config
from castle.index import SearchIndex, atomic_json
from scripts.benchmark_kis_sequences import BASELINE, SECONDS, load_cases


LEVELS = (24, 100, 200, 300)


def coverage(rows, field, thresholds=LEVELS):
    levels = {str(second): {str(k): sum(row[field] <= k for row in rows if row["second"] == second)
                            for k in thresholds} for second in SECONDS}
    levels["any"] = {str(k): len({row["case_id"] for row in rows if row[field] <= k}) for k in thresholds}
    return levels


def vote(order, relevant, key):
    totals = Counter()
    for record in order[:100]:
        totals[key(record)] += record["score"]
    winner, score = totals.most_common(1)[0]
    rest = []
    preferred = []
    for record in order:
        (preferred if key(record) == winner else rest).append(record)
    rank = next(i for i, r in enumerate(preferred + rest, 1) if r["filename"] in relevant)
    return {"winner": winner, "score": round(score, 4), "size": len(preferred), "rank": rank,
            "correct": rank <= len(preferred)}


def main():
    cfg = replace(load_config(), filter_test_cards=False)
    source = json.loads((cfg.artifacts_dir / "kis_sequences_benchmark.json").read_text(encoding="utf-8"))
    data = source["rows"]
    if len(data) != 88 or len({(row["case_id"], row["second"]) for row in data}) != 88:
        raise ValueError("Expected the reviewed 22-case/four-level ranking report")
    by_cohort = {key: list(rows) for key, rows in groupby(sorted(data, key=lambda r: r["case_set"]),
                                                        lambda r: r["case_set"])}
    by_cohort["all"] = data
    summary = {key: {"cases": len(rows) // 4,
                     "methods": {method: coverage(rows, method) for method in (BASELINE, "siglip2_hybrid", "encoder_min_rank")
                                 if method in rows[0]}} for key, rows in by_cohort.items()}
    output = cfg.artifacts_dir / "kis_coverage_and_hour_vote.json"
    atomic_json(output, {"coverage": summary})
    print("Loaded 88 historical ranks. Computing hour votes with CUDA search.", flush=True)

    index = SearchIndex(cfg)
    if index.stats["generation"] != source["generation"] or index.metadata_matcher is None:
        raise ValueError("Hour vote requires the reviewed benchmark index generation and BM25")
    cases = load_cases(index, Path("evaluation/kis_neighborhoods.json"))
    baseline = {(row["case_id"], row["second"]): row[BASELINE] for row in data}
    votes = []
    for case in cases:
        relevant = {index.records[i]["filename"] for i in case["targets"]}
        for second, query in zip(SECONDS, case["queries"], strict=True):
            ranking = index.search(query, k=len(index.records), mode="hybrid")
            rank = next(i for i, r in enumerate(ranking, 1) if r["filename"] in relevant)
            if rank != baseline[case["id"], second]:
                raise ValueError(f"Baseline rank changed for {case['id']} at {second}s")
            votes.append({"case_id": case["id"], "case_set": case["case_set"], "second": second,
                          BASELINE: rank, "hour": vote(ranking, relevant, lambda r: r["hour"]),
                          "batch_hour": vote(ranking, relevant, lambda r: (r["batch"], r["hour"]))})
    for key in summary:
        subset = [row for row in votes if key in ("all", row["case_set"])]
        summary[key]["vote"] = {}
        for mode in ("hour", "batch_hour"):
            levels = coverage([{**row, "voted_rank": row[mode]["rank"]} for row in subset], "voted_rank")
            correct = {str(s): sum(row[mode]["correct"] for row in subset if row["second"] == s) for s in SECONDS}
            summary[key]["vote"][mode] = {"coverage": levels, "winner_has_relevant": correct}
    atomic_json(output, {"coverage": summary, "vote_top": 100, "generation": source["generation"], "rows": votes})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
