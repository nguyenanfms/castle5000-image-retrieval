"""Ask the questions in experiments/evaluation/qa_metadata_eval.json to a running server and score them.

Start the server first (tools/run_competition.ps1 or uvicorn), with SEARCH_METADATA_WEIGHT set to the
configuration under test, then:
    python tools/evaluate_qa_metadata.py --label with-metadata --port 8000
Logs in with the built-in demo DRES (student / student). Uses the QA Gemini quota (one question at a time).
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


def near(image_id, anchor, tolerance=15):
    if not image_id or not anchor:
        return False
    a, b = image_id.rsplit(".", 1)[0].split("_"), anchor.rsplit(".", 1)[0].split("_")
    return a[0] == b[0] and abs(int(a[1]) - int(b[1])) <= tolerance


def score(case, answer):
    text = (answer or "").lower()
    if case["kind"] == "count":
        numbers = [int(n) for n in re.findall(r"\d+", text)]
        words = {"một": 1, "hai": 2, "ba": 3, "bốn": 4, "năm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9, "mười": 10}
        numbers += [v for w, v in words.items() if re.search(rf"\b{w}\b", text)]
        return bool(numbers) and abs(numbers[0] - int(case["answer"])) <= case.get("tolerance", 0)
    if case["kind"] == "text":
        return any(a in text for a in case["accept"])
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    cases = json.loads((ROOT / "experiments/evaluation/qa_metadata_eval.json").read_text(encoding="utf-8"))["questions"]
    if args.only:
        cases = [c for c in cases if c["id"] in args.only.split(",")]
    base = f"http://127.0.0.1:{args.port}"
    results = []
    with httpx.Client(base_url=base, timeout=400) as client:
        r = client.post("/api/login", json={"username": "student", "password": "student", "mode": "demo"})
        r.raise_for_status()
        for case in cases:
            started = time.time()
            try:
                r = client.post("/api/qa", json={"question": case["question"], "mode": "auto", "answer_language": "vi"})
                body = r.json()
            except httpx.HTTPError as exc:
                body = {"status": "error", "message": str(exc)}
            if r.status_code == 429:
                time.sleep(int(r.headers.get("Retry-After", 30)) + 1)
                r = client.post("/api/qa", json={"question": case["question"], "mode": "auto", "answer_language": "vi"})
                body = r.json()
            answer = body.get("answer") or body.get("message") or ""
            short = body.get("short_answer") or ""
            evidence = [e["image_id"] for e in body.get("evidence", [])]
            row = {"id": case["id"], "status": body.get("status"), "short": short, "answer": answer,
                   "expected": case.get("answer"), "correct": score(case, f"{short} {answer}".strip()), "found_scene": any(near(e, case.get("anchor")) for e in evidence)
                   if case.get("anchor") else None, "evidence": evidence[:6],
                   "searched": body.get("searched_count"), "examined": body.get("examined_count"),
                   "seconds": round(time.time() - started, 1)}
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            time.sleep(11)  # QA_RATE_LIMIT_PER_MIN defaults to 6
    scored = [r for r in results if r["correct"] is not None]
    summary = {"label": args.label, "correct": sum(bool(r["correct"]) for r in scored), "scored": len(scored),
               "found_scene": sum(bool(r["found_scene"]) for r in results if r["found_scene"] is not None),
               "results": results}
    out = ROOT / "output" / "evaluation" / f"qa_metadata_{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{args.label}: correct {summary['correct']}/{summary['scored']}, scene found {summary['found_scene']}"
          f"/{len([c for c in cases if c.get('anchor')])} -> {out}")


if __name__ == "__main__":
    main()
