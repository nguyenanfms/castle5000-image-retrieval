"""Evaluate staged queries, encoder pooling and simulated feedback on reviewed KIS cases."""

import argparse
import csv
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from castle.config import load_config
from castle.index import SearchIndex, atomic_json
from scripts.benchmark_kis import siglip_ranker


BASELINE = "center_crop_hybrid"
SIGLIP = "siglip2_hybrid"
SECONDS = (0, 30, 60, 90)
TOP_K = 24
FEEDBACK_WEIGHT = 0.25
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 314


def load_cases(index, review_file):
    labels = json.loads(review_file.read_text(encoding="utf-8"))
    windows_file = review_file.with_name("kis_neighborhood_candidates.json")
    windows = json.loads(windows_file.read_text(encoding="utf-8"))
    positions = {record["filename"]: i for i, record in enumerate(index.records)}
    cases = []
    for cohort, name in (("original", "kis_staged"), ("extension", "kis_staged_extension")):
        for line in review_file.with_name(f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            case = json.loads(line)
            label = labels[case["id"]]
            queries = label.get("queries", case["queries"])
            filenames = set(label["relevant"])
            if (len(queries) != len(SECONDS) or len(label["clues"]) != len(SECONDS)
                    or not all(s.strip() for s in queries + label["clues"])
                    or case["anchor"] not in filenames or not filenames <= set(windows[case["id"]])):
                raise ValueError(f"Invalid review for {case['id']}")
            cases.append({**case, "case_set": cohort, "queries": queries, "clues": label["clues"],
                          "targets": np.array([positions[f] for f in label["relevant"]])})
    if len(cases) != len(labels) or {case["id"] for case in cases} != labels.keys() or labels.keys() != windows.keys():
        raise ValueError("The review needs one entry and candidate window per case")
    return cases


def unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def score_order(scores):
    return np.argsort(-scores, kind="stable")


def rank_positions(order):
    ranks = np.empty(len(order), dtype=np.int32)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks


def min_rank_order(orders):
    ranks = np.stack([rank_positions(order) for order in orders])
    # Break equal best ranks by the next-best rank, then by index order.
    return np.lexsort(np.sort(ranks, axis=0)[::-1])


def zscore(scores):
    return (scores - scores.mean()) / max(float(scores.std()), 1e-12)


def clip_results(index, cases):
    if index.metadata_matcher is None:
        raise ValueError(f"BM25 needed for this comparison: {index.metadata_error}")

    def hybrid(visual, text):
        return visual + index.metadata_matcher.bonus(text, visual, index.cfg.metadata_weight)

    @lru_cache(maxsize=256)
    def score(text):
        return hybrid(index.matrix @ unit(index.query_vector(text)), text)

    rows, baseline_orders = [], []
    for case in cases:
        targets = case["targets"]
        prefix = []
        full_sum = np.zeros(len(index.records))
        clue_sum = np.zeros_like(full_sum)
        best_rank = len(index.records)
        for second, query, clue in zip(SECONDS, case["queries"], case["clues"], strict=True):
            full_scores = score(query)
            order = score_order(full_scores)
            baseline_rank = int(rank_positions(order)[targets].min())
            prefix.append(order)
            full_sum += zscore(full_scores)
            clue_sum += zscore(score(clue))
            orders = {BASELINE: order, "prefix_zscore": score_order(full_sum),
                      "clause_zscore": score_order(clue_sum), "prefix_min_rank": min_rank_order(prefix)}
            row = {"case_set": case["case_set"], "case_id": case["id"], "split": case["split"],
                   "second": second, "query": query, "clue": clue, "feedback_proxy": "", "feedback_top1": ""}
            if baseline_rank > TOP_K:
                shortlist = order[:TOP_K]
                similarity = index.matrix[shortlist] @ index.matrix[targets].T
                closest = shortlist[similarity.max(axis=1).argmax()]
                text_vector = unit(index.query_vector(query))
                for method, feedback in (("rocchio_proxy", closest), ("rocchio_top1", shortlist[0])):
                    visual = index.matrix @ unit(text_vector + FEEDBACK_WEIGHT * index.matrix[feedback])
                    orders[method] = score_order(hybrid(visual, query))
                    row[method.replace("rocchio_", "feedback_")] = index.records[feedback]["filename"]
            else:
                orders.update(rocchio_proxy=order, rocchio_top1=order)
            row.update({name: int(rank_positions(ranking)[targets].min()) for name, ranking in orders.items()})
            best_rank = min(best_rank, baseline_rank)
            row["best_baseline_so_far"] = best_rank
            rows.append(row)
            baseline_orders.append(order)
    return rows, baseline_orders


def add_siglip(index, cases, rows, baseline_orders, args):
    import torch

    index.encoder = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    rank = siglip_ranker(index.cfg, index, args.siglip_index_dir, text_weights=args.siglip_text_weights,
                           tokenizer_path=args.siglip_tokenizer, device=args.siglip_device)
    indices = {record["item_name"]: i for i, record in enumerate(index.records)}
    targets = {case["id"]: case["targets"] for case in cases}
    # CLIP score vectors were generated before loading the SigLIP 2 text tower.
    for row, clip_order in zip(rows, baseline_orders, strict=True):
        siglip_order = np.array([indices[item] for item in rank(row["query"], "hybrid")])
        relevant = targets[row["case_id"]]
        row[SIGLIP] = int(rank_positions(siglip_order)[relevant].min())
        row["encoder_min_rank"] = int(rank_positions(min_rank_order((clip_order, siglip_order)))[relevant].min())


def paired_summary(rows, methods):
    """Resample whole cases and keep all levels and paired ranks together."""
    result = {}
    for cohort in sorted({row["case_set"] for row in rows}):
        group = [row for row in rows if row["case_set"] == cohort]
        keys = {(row["case_id"], int(row["second"])): row for row in group}
        cases = sorted({row["case_id"] for row in group})
        if len(keys) != len(group) or len(keys) != len(cases) * len(SECONDS):
            raise ValueError(f"Expected exactly four distinct levels per case in {cohort}")
        values = np.array([[[int(keys[case, second][method]) for method in methods]
                            for second in SECONDS] for case in cases])
        if (values < 1).any():
            raise ValueError("Ranks must be positive")
        draw = np.random.default_rng(BOOTSTRAP_SEED).integers(len(cases), size=(BOOTSTRAP_DRAWS, len(cases)))
        baseline = values[:, :, 0]
        levels = {}
        for position, label in enumerate((*map(str, SECONDS), "all")):
            sl = slice(position, position + 1) if label != "all" else slice(None)
            reference = baseline[:, sl]
            scores = {}
            for i, method in enumerate(methods):
                ranks = values[:, sl, i]
                delta = {}
                for metric, transform in (("hit5", lambda r: (r <= 5).astype(float)),
                                          ("hit24", lambda r: (r <= TOP_K).astype(float)),
                                          ("mrr", lambda r: 1.0 / r)):
                    differences = (transform(ranks) - transform(reference)).mean(axis=1)
                    limits = np.quantile(differences[draw].mean(axis=1), [0.025, 0.975])
                    delta[metric] = {"estimate": round(float(differences.mean()), 6),
                                     "ci95": [round(float(limit), 6) for limit in limits]}
                scores[method] = {"hits5": int((ranks <= 5).sum()), "hits24": int((ranks <= TOP_K).sum()),
                                  "median_rank": float(np.median(ranks)), "delta_vs_clip_hybrid": delta,
                                  "up_equal_down": [int((ranks < reference).sum()), int((ranks == reference).sum()),
                                                    int((ranks > reference).sum())]}
            levels[label] = scores
        result[cohort] = {"cases": len(cases), "levels": levels}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=Path("evaluation/kis_neighborhoods.json"))
    parser.add_argument("--siglip-index-dir", type=Path)
    parser.add_argument("--siglip-text-weights", type=Path)
    parser.add_argument("--siglip-tokenizer", type=Path)
    parser.add_argument("--siglip-device", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()
    if args.siglip_text_weights and not args.siglip_index_dir:
        parser.error("--siglip-text-weights requires --siglip-index-dir")
    if args.siglip_tokenizer and not args.siglip_text_weights:
        parser.error("--siglip-tokenizer requires --siglip-text-weights")

    cfg = replace(load_config(), filter_test_cards=False)
    index = SearchIndex(cfg)
    cases = load_cases(index, args.review)
    rows, baseline_orders = clip_results(index, cases)
    methods = [BASELINE, "prefix_zscore", "clause_zscore", "prefix_min_rank", "rocchio_proxy", "rocchio_top1"]
    if args.siglip_index_dir:
        add_siglip(index, cases, rows, baseline_orders, args)
        methods += [SIGLIP, "encoder_min_rank"]

    original_csv = cfg.artifacts_dir / "kis_paired_ranks.csv"
    with original_csv.open(encoding="utf-8-sig", newline="") as source:
        previous = list(csv.DictReader(source))
    if len(previous) != 88:
        raise ValueError("Expected 88 rows in the historical paired ranks")
    summary = {"generation": index.stats["generation"], "bootstrap_draws": BOOTSTRAP_DRAWS,
               "bootstrap_seed": BOOTSTRAP_SEED, "feedback_weight": FEEDBACK_WEIGHT,
               "reviewed_labels": {case["id"]: len(case["targets"]) for case in cases},
               "historical": paired_summary(previous, [BASELINE, SIGLIP, "ensemble_rrf", "overlap_hybrid"]),
               "reviewed": paired_summary(rows, methods), "rows": rows}
    atomic_json(cfg.artifacts_dir / "kis_sequences_benchmark.json", summary)
    print(f"Wrote reviewed and historical paired comparisons for {len(rows)} + {len(previous)} rows.")


if __name__ == "__main__":
    main()
