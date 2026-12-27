"""Recompute P@K, R@K, MAP, MRR, nDCG and Hit@K from the saved 50-query KIS run (no model calls)."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


REPORT = (
    Path(__file__).resolve().parent.parent
    / "output/evaluation/kis50-llm-planner-no-verify.json"
)


def scores(row, side, k):
    relevant = set(row["ground_truth"])
    retrieved = row[side]["top100"][:k]
    assert relevant and len(retrieved) == len(set(retrieved)) == k
    assert row[side]["top10"] == row[side]["top100"][:10]
    hits = [int(image_id in relevant) for image_id in retrieved]
    num_hits = sum(hits)
    ap = sum(
        sum(hits[:rank]) / rank
        for rank, hit in enumerate(hits, 1)
        if hit
    ) / min(k, len(relevant))
    rr = next((1 / rank for rank, hit in enumerate(hits, 1) if hit), 0)
    dcg = sum(hit / math.log2(rank + 1) for rank, hit in enumerate(hits, 1))
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return num_hits / k, num_hits / len(relevant), ap, rr, dcg / idcg, int(num_hits > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT, help="Completed 50-query ranking JSON")
    report = json.loads(parser.parse_args().report.read_text(encoding="utf-8"))
    rows = report["results"]
    assert len(rows) == report["cases_expected"] == 50 and not report["errors"]
    print("mode    K  Precision    Recall       MAP       MRR      nDCG       Hit")
    for side in ("before", "after"):
        for k in (1, 5, 10, 50, 100):
            values = [mean(col) for col in zip(*(scores(r, side, k) for r in rows))]
            print(f"{side:6} {k:3} " + " ".join(f"{v:9.4f}" for v in values))
