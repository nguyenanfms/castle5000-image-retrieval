"""Does the search tab's Gemini check help? Rank of the right frame before and after it, on the Vietnamese set.

For each query of the selected dataset: plan -> search (top 50) -> /api/search/verify with the
tab's settings (all 50 ids, limit 10), then the tab's order: matches first, partial and unchecked in search order,
rejected last. Also reports where the right frame was: checked or not, and its verdict.

    python tools/evaluate_kis_verify.py --port 8000
"""
import argparse
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from evaluate_kis_vi import DEFAULT_DATASET, matches_ground_truth, post, rank_of, summary  # noqa: E402

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


def tab_order(ids, verdicts):
    rank = {"yes": 0, "no": 2}
    return [x for _, _, x in sorted((rank.get((verdicts.get(x) or {}).get("match"), 1), i, x) for i, x in enumerate(ids))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--label", default="kis-verify")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()
    cases = json.loads(args.dataset.read_text(encoding="utf-8"))["queries"]
    rows = []
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=180) as client:
        client.post("/api/login", json={"username": "student", "password": "student", "mode": "demo"}).raise_for_status()
        for case in cases:
            plan = post(client, "/api/search/plan", {"query": case["query"], "language": "auto"})
            body = {"query": plan["global_query_en"], "detail_queries": plan["detail_queries_en"],
                    "conditions": plan["conditions"], "mode": "clip_region", "k": 50}
            ids = [r["id"] for r in post(client, "/api/search", body)["results"]]
            started = time.time()
            checked = post(client, "/api/search/verify", {"query": body["query"], "detail_queries": body["detail_queries"],
                                                          "conditions": body["conditions"], "image_ids": ids,
                                                          "language": "vi", "limit": args.limit})
            verdicts = checked.get("verdicts") or {}
            right = next((x for x in verdicts if matches_ground_truth(x, case)), None)
            row = {"id": case["id"], "source": case["source"], "search": rank_of(ids, case),
                   "shown": rank_of(tab_order(ids, verdicts), case),
                   "right_checked": right is not None, "right_verdict": (verdicts.get(right) or {}).get("match"),
                   "yes": sum(v.get("match") == "yes" for v in verdicts.values()), "seconds": round(time.time() - started, 1)}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    report = {"label": args.label, "results": rows, "search": summary([r["search"] for r in rows]),
              "shown": summary([r["shown"] for r in rows]),
              "right_checked": sum(r["right_checked"] for r in rows), "right_rejected": sum(r["right_verdict"] == "no" for r in rows)}
    out = ROOT / "output" / "evaluation" / f"{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"search {report['search']}\nshown  {report['shown']}\nright frame checked {report['right_checked']}/{len(rows)}, "
          f"rejected {report['right_rejected']} -> {out}")


if __name__ == "__main__":
    main()
