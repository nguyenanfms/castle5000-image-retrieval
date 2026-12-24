"""Vietnamese KIS through the running server, as the search tab runs it: plan (Gemini) -> search.

Uses experiments/evaluation/kis_vi_eval.json by default. Each query runs as written and as a lightly retyped variant (drops
"màu ", "đang ", the final period), so a score shows both accuracy and how much a small typing change moves the
ranking. For every blend weight w the search vector is the plan's English text plus w x the Vietnamese text.

    python tools/evaluate_kis_vi.py --port 8000 --weights 0,0.5,1
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "experiments/evaluation/kis_vi_eval.json"
if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


def near(image_id, anchor, tolerance=15):
    a, b = image_id.rsplit(".", 1)[0].split("_"), anchor.rsplit(".", 1)[0].split("_")
    return a[0] == b[0] and abs(int(a[1]) - int(b[1])) <= tolerance


def variant(text):
    return re.sub(r"\s+", " ", re.sub(r"\b(?:màu|đang)\s+", "", text)).strip().rstrip(".")


def post(client, path, body):
    for _ in range(6):
        r = client.post(path, json=body)
        if r.status_code != 429:
            r.raise_for_status()
            return r.json()
        time.sleep(int(r.headers.get("Retry-After", 20)) + 1)
    r.raise_for_status()


def matches_ground_truth(image_id, case):
    if "ground_truth" in case:
        return image_id in case["ground_truth"]
    return near(image_id, case["anchor"])


def rank_of(ids, case):
    return next((i + 1 for i, image_id in enumerate(ids) if matches_ground_truth(image_id, case)), None)


def summary(ranks):
    n = len(ranks)
    hit = lambda k: sum(1 for r in ranks if r and r <= k) / n  # noqa: E731
    return {"R@1": round(hit(1), 3), "R@5": round(hit(5), 3), "R@10": round(hit(10), 3), "R@50": round(hit(50), 3),
            "MRR": round(sum(1 / r for r in ranks if r) / n, 3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--weights", default="0,0.5,1")
    parser.add_argument("--label", default="kis-vi")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()
    weights = [float(w) for w in args.weights.split(",")]
    cases = json.loads(args.dataset.read_text(encoding="utf-8"))["queries"]
    rows = []
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=120) as client:
        client.post("/api/login", json={"username": "student", "password": "student", "mode": "demo"}).raise_for_status()
        for case in cases:
            row = {"id": case["id"], "anchor": case["anchor"], "source": case["source"], "ranks": {}}
            for kind, text in (("typed", case["query"]), ("retyped", variant(case["query"]))):
                plan = post(client, "/api/search/plan", {"query": text, "language": "auto"})
                for w in weights:
                    found = post(client, "/api/search", {
                        "query": plan["global_query_en"], "detail_queries": plan["detail_queries_en"],
                        "conditions": plan["conditions"], "mode": "clip_region", "k": 50,
                        "original_query": text, "original_weight": w})
                    row["ranks"][f"{kind}@{w}"] = rank_of([r["id"] for r in found["results"]], case)
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    report = {"label": args.label, "weights": weights, "results": rows, "summary": {}}
    for w in weights:
        typed = [r["ranks"][f"typed@{w}"] for r in rows]
        retyped = [r["ranks"][f"retyped@{w}"] for r in rows]
        native_typed = [r["ranks"][f"typed@{w}"] for r in rows if r["source"] == "native"]
        # stable: both spellings land in the same band (top 1 / top 10 / beyond)
        band = lambda r: 0 if r == 1 else 1 if r and r <= 10 else 2  # noqa: E731
        report["summary"][str(w)] = {"typed": summary(typed), "retyped": summary(retyped),
                                     "stable": round(sum(band(a) == band(b) for a, b in zip(typed, retyped)) / len(rows), 3),
                                     "native_typed": summary(native_typed) if native_typed else None}
    out = ROOT / "output" / "evaluation" / f"{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for w, s in report["summary"].items():
        print(f"w={w}: typed {s['typed']} | retyped {s['retyped']} | stable {s['stable']} | native {s['native_typed']}")
    print("->", out)


if __name__ == "__main__":
    main()
