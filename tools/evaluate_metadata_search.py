"""Does the Gemini metadata help search? Rank of the right frame with and without the metadata match.

Uses experiments/evaluation/kis_metadata_eval.json (queries written from the images, not from metadata)
plus the reviewed dev queries. A hit is the anchor or a frame of the same hour within --tolerance seconds.
Two paths are measured, both through the real SearchEngine:
  global  - whole-image ranking (what KIS search and QA candidate search start from)
  qa      - SearchEngine.search with the query only (the call QA makes)

Usage: python tools/evaluate_metadata_search.py [--weights 0,0.5,1,1.5,2,3]
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(ROOT / "backend"))
if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from app.config import Settings  # noqa: E402
from app.query_parser import split_query  # noqa: E402
from app.search import SearchEngine  # noqa: E402


def load_queries():
    rows = json.loads((ROOT / "experiments/evaluation/kis_metadata_eval.json").read_text(encoding="utf-8"))["queries"]
    dev = ROOT / "experiments/evaluation/annotations/private/shortlist/dev-queries.json"
    if dev.exists():
        rows += [{"anchor": q["answers"][0], "query": q["query"]} for q in json.loads(dev.read_text(encoding="utf-8"))
                 if q.get("query") and q.get("answers")]
    return rows


def is_hit(image_id, anchor, tolerance):
    h1, s1 = image_id[:-4].split("_")
    h2, s2 = anchor[:-4].split("_")
    return h1 == h2 and abs(int(s1) - int(s2)) <= tolerance


def first_hit(ids, anchor, tolerance):
    return next((r for r, i in enumerate(ids, 1) if is_hit(i, anchor, tolerance)), None)


def summary(ranks):
    n = len(ranks)
    found = [r for r in ranks if r]
    out = {f"R@{k}": sum(1 for r in found if r <= k) / n for k in (1, 5, 10, 50, 100)}
    out["MRR"] = sum(1 / r for r in found) / n
    out["median_rank"] = sorted(r or 10**6 for r in ranks)[n // 2]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="0,0.5,1,1.5,2,3")
    parser.add_argument("--qa-weights", default="0,0.5")
    parser.add_argument("--events", default="0:0:0", help="window:share:one,... e.g. 0:0:0,14:0.3:1")
    parser.add_argument("--tolerance", type=int, default=15)
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "evaluation" / "metadata_search.json")
    args = parser.parse_args()
    queries = load_queries()
    settings = Settings()
    engine = SearchEngine(settings)
    if engine.metadata_matcher is None:
        sys.exit("No metadata loaded (data/image-metadata/manifest.json missing?)")
    print(f"{len(queries)} queries, metadata for {engine.metadata_matcher.coverage}/{engine.num_images} images")

    vectors = [asyncio.run(engine.encode_text(q["query"])) for q in queries]
    report = {"queries": len(queries), "tolerance_s": args.tolerance, "global": {}, "per_query": []}
    per_query = {q["anchor"]: {"query": q["query"]} for q in queries}
    # Event options under test: (window seconds, share, one frame per event); "0,0,0" is frame by frame.
    variants = [tuple(float(v) for v in x.split(":")) for x in args.events.split(",")]
    for window, share, one in variants:
      settings.search_event_window_s, settings.search_event_share, settings.search_one_per_event = int(window), share, bool(one)
      for entity in (False, True):
        for w in [float(x) for x in args.weights.split(",")]:
            if entity and w == 0:
                continue
            settings.search_metadata_weight = w
            ranks = []
            for q, vec in zip(queries, vectors):
                details = split_query(q["query"]) if entity else ()
                ids = [row["id"] for row in engine.rank_global(q["query"], vec, engine.num_images, details)]
                ranks.append(first_hit(ids, q["anchor"], args.tolerance))
                per_query[q["anchor"]][f"{'e' if entity else 'w'}{w}ev{int(window)}/{share}/{int(one)}"] = ranks[-1]
            label = f"{'scene+entity' if entity else 'scene'} w{w} ev{int(window)}/{share}/{int(one)}"
            report["global"][label] = summary(ranks)
            s = report["global"][label]
            print(f"{label:<30} " + "  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()))
    # The call QA makes: SearchEngine.search (global score fused with region scores), top 100.
    report["qa"] = {}
    for w in [float(x) for x in args.qa_weights.split(",") if x]:
        settings.search_metadata_weight = w
        engine._cache.clear()
        ranks = []
        for q in queries:
            rows, _ = asyncio.run(engine.search(q["query"], 100, split_query(q["query"])))
            ranks.append(first_hit([r["id"] for r in rows], q["anchor"], args.tolerance))
            per_query[q["anchor"]][f"qa_w{w}"] = ranks[-1]
        report["qa"][str(w)] = summary(ranks)
        s = report["qa"][str(w)]
        print(f"qa w {w:<4} " + "  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()))
    report["per_query"] = list(per_query.values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", args.output)


if __name__ == "__main__":
    main()
