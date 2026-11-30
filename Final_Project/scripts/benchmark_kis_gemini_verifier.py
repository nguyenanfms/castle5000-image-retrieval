"""Compare one production KIS image-selection call per model on reviewed candidate groups."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import re
from time import monotonic

import httpx

from castle.auto_answer import AutoAnswer, AutoAnswerError, hint_deadline
from castle.config import load_config
from castle.index import SearchIndex, atomic_json
from scripts.benchmark_gemini_synthetic import LOCAL_TZ, percentiles


MODELS = ("gemini-3.8-flash", "gemini-4-hydrogen")
LIMIT = 15


def reviewed_cases(index, path):
    report = json.loads((index.cfg.artifacts_dir / "kis_live_retrieval_accuracy.json").read_text(encoding="utf-8"))
    if report["generation"] != index.stats["generation"]:
        raise ValueError("The live candidate report belongs to another index generation")
    source = {(row["case_id"], row["second"]): row for row in report["rows"]}
    records = {record["filename"]: record for record in index.records}
    cases = []
    seen = set()
    for label in json.loads(path.read_text(encoding="utf-8")):
        key = (label["id"], label["second"])
        row = source[key]
        order = row["verifier_candidates"]
        correct = set(label["correct"])
        uncertain = set(label.get("uncertain", ()))
        if (key in seen or len(set(order)) != 8 or not (correct | uncertain) <= set(order)
                or not set(row["labeled_candidates"]) <= correct or correct & uncertain
                or (not correct and uncertain)):
            raise ValueError(f"Invalid reviewed group {key}")
        seen.add(key)
        cases.append({**label, "query": row["query"], "records": [records[filename] for filename in order]})
    if not cases:
        raise ValueError("At least one reviewed group is needed")
    return cases


def review(answerer, case):
    row = {"id": case["id"], "second": case["second"], "model": answerer.model,
           "has_target": bool(case["correct"]), "correct_frames": case["correct"],
           "candidates": [r["filename"] for r in case["records"]],
           "started_at": datetime.now(LOCAL_TZ).isoformat(timespec="seconds")}
    start = monotonic()
    deadline_token = hint_deadline.set(start + LIMIT)
    try:
        decision = answerer._review("KIS", case["query"], case["records"])
        selected = decision.record["filename"] if decision is not None else None
        row["selected"] = selected
        if selected is None:
            row["outcome"] = "abstained"
        elif selected in case["correct"]:
            row["outcome"] = "correct"
        elif selected in case.get("uncertain", ()):
            row["outcome"] = "uncertain"
        else:
            row["outcome"] = "wrong_selection"
        if decision is not None:
            row["observation"] = decision.observation
    except TimeoutError:
        row.update(outcome="error", error="timeout")
    except AutoAnswerError as exc:
        match = re.search(r"HTTP (\d{3})", str(exc))
        row.update(outcome="error", error=f"HTTP {match[1]}" if match else str(exc))
    finally:
        hint_deadline.reset(deadline_token)
    row["seconds"] = round(monotonic() - start, 3)
    return row


def report(state, rows, cases):
    summary = {}
    for model in MODELS:
        selected = [r for r in rows if r["model"] == model]
        returned = [r["seconds"] for r in selected if r["outcome"] != "error"]
        model_summary = {"attempts": len(selected), "latency": percentiles(returned),
                         "errors": dict(Counter(r["error"] for r in selected if r["outcome"] == "error"))}
        for name, target in (("target_present", True), ("target_absent", False)):
            model_summary[name] = dict(Counter(r["outcome"] for r in selected if r["has_target"] == target))
        summary[model] = model_summary
    return {"state": state, "groups": len(cases), "thinking": "LOW", "seconds_per_call": LIMIT,
            "summary": summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=Path("evaluation/kis_verifier_cases.json"))
    parser.add_argument("--dry-run", action="store_true", help="Validate local cases without calling Gemini")
    args = parser.parse_args()
    cfg = load_config()
    cases = reviewed_cases(SearchIndex(cfg), args.review)
    if args.dry_run:
        print(f"Reviewed groups: {len(cases)}, with a target: {sum(bool(c['correct']) for c in cases)}")
        return 0

    output = cfg.artifacts_dir / "kis_gemini_verifier_comparison.json"
    rows = []
    answerers = []
    atomic_json(output, report("running", rows, cases))
    try:
        for model in MODELS:
            answerer = AutoAnswer(cfg)
            answerers.append(answerer)
            if answerer.provider != "gemini" or not answerer.key:
                raise ValueError("Start with a valid Gemini API key in the process environment")
            answerer.model = model
            answerer.thinking = "LOW"
            answerer.fallback_model = None
            try:
                ready = answerer.client.get(f"v1beta/models/{model}",
                                            headers={"x-goog-api-key": answerer.key}, timeout=7)
            except httpx.RequestError:
                atomic_json(output, report("preflight_connection_error", rows, cases))
                return 1
            if not ready.is_success:
                atomic_json(output, report(f"preflight_http_{ready.status_code}", rows, cases))
                return 1

        with ThreadPoolExecutor(max_workers=4) as workers:
            for start in range(0, len(cases), 2):
                jobs = [workers.submit(review, answerer, case) for case in cases[start:start + 2]
                        for answerer in answerers]
                rows.extend(job.result() for job in jobs)
                atomic_json(output, report("running", rows, cases))
                print(f"{len(rows)}/{len(cases) * len(MODELS)} requests complete", flush=True)
                if any(row.get("error") in ("HTTP 401", "HTTP 403") for row in rows[-len(jobs):]):
                    atomic_json(output, report("key_rejected", rows, cases))
                    return 1
    finally:
        for answerer in answerers:
            answerer.close()
    atomic_json(output, report("complete", rows, cases))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
