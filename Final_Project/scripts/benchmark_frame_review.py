"""Measure the local single-frame review route on the existing 96 reviewed KIS pairs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from time import monotonic
from urllib.parse import urlparse

import httpx

from castle.auto_answer import OLLAMA_FRAME_MODEL
from castle.config import load_config
from castle.index import SearchIndex, atomic_json
from scripts.benchmark_gemini_synthetic import percentiles
from scripts.benchmark_kis_cascade import wilson


def run_request(client, record, kind, hint):
    start = monotonic()
    try:
        response = client.post("/api/image/review", json={"key": record["key"], "kind": kind, "hint": hint})
        value = response.json()
        result = {"review": value} if response.is_success else {"error": f"HTTP {response.status_code}: {value.get('detail', '')}"}
    except httpx.RequestError as exc:
        result = {"error": type(exc).__name__}
    return {"filename": record["filename"], "seconds": round(monotonic() - start, 3), **result}


def summarize(rows):
    summary = {"completed": len(rows), "errors": dict(Counter(r["error"] for r in rows if "error" in r)),
               "p50_p95_success": percentiles([r["seconds"] for r in rows if "review" in r])}
    for label in ("positive", "negative", "uncertain"):
        pairs = [r for r in rows if r["label"] == label]
        scored = [r for r in pairs if "review" in r]
        passed = sum(r["review"]["status"] == "supported" for r in scored)
        summary[label] = {"n": len(pairs), "scored": len(scored), "accepted": passed,
                          "wilson95": wilson(passed, len(scored)),
                          "verdicts": dict(Counter(r["review"]["status"] for r in scored))}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    parser.add_argument("--expected-model", default=OLLAMA_FRAME_MODEL)
    parser.add_argument("--output", type=Path, help="Use a separate report when comparing models")
    args = parser.parse_args()
    if urlparse(args.url).hostname not in {"127.0.0.1", "localhost"}:
        parser.error("The benchmark must target a local Castle server")
    cfg = load_config()
    index = SearchIndex(cfg)
    records = {r["filename"]: r for r in index.records}
    cases = {c["id"]: c for c in map(json.loads, Path("evaluation/kis_staged.jsonl").read_text(encoding="utf-8").splitlines())}
    labels = json.loads(Path("evaluation/kis_checklist_review.json").read_text(encoding="utf-8"))
    rows = []
    gpu_samples = []
    output = args.output or (cfg.artifacts_dir / "kis_ollama_frame_review.json")
    with httpx.Client(base_url=args.url, timeout=cfg.auto_budget_seconds + 8, trust_env=False) as client:
        status = client.get("/api/status").raise_for_status().json()
        if status.get("frame_review", {}).get("ollama") != args.expected_model:
            raise ValueError("The server is using a different local model")
        warmup = run_request(client, records["15_1446.jpg"], "QA", "Các chụp đèn treo phía trên đảo bếp có màu gì?")
        print(json.dumps({"warmup_qa": warmup}, ensure_ascii=False), flush=True)
        if "error" in warmup:
            raise ValueError(warmup["error"])

        def save(state):
            atomic_json(output, {"state": state, "model": args.expected_model, "summary": summarize(rows),
                                 "warmup_qa": warmup, "rows": rows, "gpu_memory_mib_samples": gpu_samples,
                                 "max_sampled_gpu_mib": max(gpu_samples, default=None)})

        for case_id, groups in labels.items():
            clue = cases[case_id]["queries"][3]
            for label, filenames in groups.items():
                for filename in filenames:
                    row = run_request(client, records[filename], "KIS", clue)
                    rows.append({"case": case_id, "label": label, **row})
            try:
                used = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                               text=True, timeout=3).splitlines()[0]
                gpu_samples.append(int(used))
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                pass
            save("running")
            print(f"{len(rows)} pairs complete", flush=True)
        save("complete")
    print(json.dumps(summarize(rows), indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
