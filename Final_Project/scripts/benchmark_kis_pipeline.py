"""Measure Castle Local KIS prepare requests against Gemini using mock DRES."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import ContextVar
import json
import os
from pathlib import Path
import sys
from time import monotonic
from unittest.mock import patch

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
import httpx

from castle.app import create_app
from castle.auto_answer import AutoAnswer, GEMINI_PRIMARY, GEMINI_FALLBACK
from castle.config import load_config
from castle.index import SearchIndex, atomic_json
from scripts.benchmark_gemini_synthetic import percentiles
from scripts.benchmark_kis_sequences import SECONDS, load_cases


trace = ContextVar("benchmark_trace")


class TracedAnswerer(AutoAnswer):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.post = self.client.post
        self.client.post = self.traced_post

    def traced_post(self, url, **kwargs):
        calls, inject = trace.get()
        model = url.split("/")[-1].split(":")[0]
        entry = {"model": model, "images": sum("inlineData" in p for p in kwargs["json"]["contents"][0]["parts"])}
        calls.append(entry)
        started = monotonic()
        try:
            if inject and model == GEMINI_PRIMARY and entry["images"] == 8:
                entry.update(status=503, injected=True)
                return httpx.Response(503, request=httpx.Request("POST", "https://benchmark.invalid/"))
            response = self.post(url, **kwargs)
            entry["status"] = response.status_code
            return response
        except httpx.RequestError as exc:
            entry["error"] = type(exc).__name__
            raise
        finally:
            entry["seconds"] = round(monotonic() - started, 3)


def run_round(app, job):
    case, level, targets, inject = job
    calls = []
    ctx = trace.set((calls, inject))
    try:
        client = TestClient(app)
        evaluation = "local-practice"
        client.post("/api/dres/login", json={"mode": "mock"}).raise_for_status()
        client.post("/api/dres/select", json={"evaluation": evaluation}).raise_for_status()
        ref = client.get("/api/dres/task").raise_for_status().json()["ref"]
        client.post("/api/dres/auto/mode", json={"evaluation": evaluation, "enabled": True}).raise_for_status()
        hint = "\n".join(case["clues"][:level + 1])
        started = monotonic()
        response = client.post("/api/dres/auto/prepare", json={"hint": hint, "task_ref": ref, "mode": "hybrid"})
        seconds = round(monotonic() - started, 3)
    finally:
        trace.reset(ctx)
    payload = response.json()
    preview = payload.get("preview") or {}
    selected = (preview.get("evidence") or {}).get("filename")
    candidates = [r["filename"] for r in payload.get("results", [])]
    error = payload.get("verification_error") or payload.get("detail")
    return {"id": case["id"], "second": SECONDS[level], "seconds": seconds, "status": response.status_code,
            "hint": hint, "query": payload.get("query"), "calls": calls, "target_in_top24": bool(targets.intersection(candidates)),
            "selected": selected, "selected_labeled_target": selected in targets, "error": error,
            "fallback": any(call["model"] == GEMINI_FALLBACK for call in calls), "injected": inject}


def summarize(rows):
    return {"rounds": len(rows), "latency_all": percentiles([r["seconds"] for r in rows]),
            "latency_without_error": percentiles([r["seconds"] for r in rows if not r["error"]]),
            "with_error": sum(bool(r["error"]) for r in rows), "with_preview": sum(bool(r["selected"]) for r in rows),
            "selected_labeled_target": sum(r["selected_labeled_target"] for r in rows),
            "target_in_top24": sum(r["target_in_top24"] for r in rows), "fallback_rounds": sum(r["fallback"] for r in rows),
            "latency_fallback": percentiles([r["seconds"] for r in rows if r["fallback"]]),
            "requests": dict(Counter(f'{c["model"]} {c.get("status", c.get("error"))}' for r in rows for c in r["calls"]
                                     if not c.get("injected")))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pipeline-only", action="store_true", help="Skip paid cascade and standalone checklist")
    args = parser.parse_args()
    cfg = load_config()
    index = SearchIndex(cfg)
    cases = load_cases(index, Path("evaluation/kis_neighborhoods.json"))
    jobs = [(case, level, {index.records[i]["filename"] for i in case["targets"]}, False)
            for case in cases for level in range(len(SECONDS))]
    print(f"Validated {len(jobs)} rounds", flush=True)
    if not args.live:
        return
    forced = [(*job[:3], True) for job in jobs if job[1] == 2][:8]
    output = cfg.artifacts_dir / "kis_gemini_pipeline.json"
    rows = []
    injected = []

    def save(state):
        atomic_json(output, {"state": state, "model": GEMINI_PRIMARY, "index_generation": index.stats["generation"],
                             "workers": args.workers, "budget_seconds": cfg.auto_budget_seconds,
                             "summary": summarize(rows), "forced_503_summary": summarize(injected),
                             "rows": rows, "forced_503_rows": injected})

    with patch.dict(os.environ, {"CASTLE_AUTO_PROVIDER": "gemini", "CASTLE_GEMINI_MODEL": GEMINI_PRIMARY,
                                 "CASTLE_GEMINI_THINKING": "LOW", "CASTLE_KIS_VERIFY": "checklist"}):
        with httpx.Client(base_url="https://generativelanguage.googleapis.com/", timeout=10) as preflight:
            response = preflight.get(f"v1beta/models/{GEMINI_PRIMARY}", headers={"x-goog-api-key": os.environ.get("GEMINI_API_KEY", "")})
            print(f"Gemini model lookup HTTP {response.status_code}", flush=True)
            if response.status_code != 200:
                raise SystemExit(2)
        index.query_vector("people in a kitchen")
        app = create_app(cfg, index_factory=lambda _: index, auto_answer_factory=TracedAnswerer, enable_hint_pipeline=True)
        with TestClient(app), ThreadPoolExecutor(max_workers=args.workers) as pool:
            try:
                for batch, results in ((jobs, rows), (forced, injected)):
                    for future in as_completed([pool.submit(run_round, app, job) for job in batch]):
                        results.append(future.result())
                        save("running")
                        print(f"Production {len(rows)}/{len(jobs)} | injected {len(injected)}/{len(forced)}", flush=True)
            except Exception:
                save("interrupted")
                raise
    save("complete")
    print(json.dumps({"production": summarize(rows), "forced_503": summarize(injected)}, indent=2), flush=True)
    if not args.pipeline_only:
        from scripts.benchmark_kis_cascade import run_live_experiments

        run_live_experiments(cfg, index, cases)


if __name__ == "__main__":
    main()
