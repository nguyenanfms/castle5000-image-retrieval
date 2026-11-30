"""Measure local Qwen QA with retrieved, oracle single, and oracle paired evidence."""

import argparse
import base64
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import re
from time import monotonic
import unicodedata
from urllib.parse import urlparse

import httpx
from PIL import Image

from castle.auto_answer import (AutoAnswer, AutoAnswerError, FrameReview, OLLAMA_FRAME_MODEL,
                                QA_UNCERTAIN_ANSWER, hint_deadline)
from castle.config import load_config
from castle.index import SearchIndex, atomic_json
from scripts.benchmark_frame_review import run_request
from scripts.benchmark_gemini_synthetic import percentiles


GROUP_COUNTS = {"color": 4, "count": 4, "object": 4, "position": 4, "pair": 4, "insufficient": 4}


def normalize_answer(text):
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
    value = " ".join(words)
    value = re.sub(r"^(?:màu sắc là|màu|ở|nằm ở|có|là)\s+(?=\S)", "", value)
    value = re.sub(r"^(?:đang cầm|một (?:chiếc|tấm|quả))\s+", "", value)
    value = re.sub(r"^(?:phía bên|phía|bên)\s+(?=(?:trái|phải)$)", "", value)
    numbers = re.fullmatch(r"(\d+|hai|ba|bốn|two|three|four) (?:người|cái|chiếc|tấm|people|lights)", value)
    return numbers[1] if numbers else value


def classify(row, answers):
    if "error" in row:
        error = row["error"]
        return "timeout" if "timeout" in error.lower() or error.startswith("HTTP 504") else "error"
    review = row["review"]
    if review["status"] != "supported" or not review["answer"].strip():
        return "abstain"
    if not answers:
        return "unsupported"
    return "correct" if normalize_answer(review["answer"]) in {normalize_answer(answer) for answer in answers} else "wrong"


def load_cases(path, names):
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if Counter(row["category"] for row in cases) != GROUP_COUNTS or len({row["id"] for row in cases}) != len(cases):
        raise ValueError("Expected four QA cases in each of the six categories.")
    for case in cases:
        if (not case["question"].strip() or not case["evidence"].strip() or not case["event_id"]
                or not all(query.strip() for query in case["search"])
                or len(case["search"]) != len(case["frames"]) or len(set(case["frames"])) != len(case["frames"])
                or not 1 <= len(case["frames"]) <= 2 or not set(case["frames"]) <= names
                or (case["category"] == "pair" and len(case["frames"]) != 2)
                or bool(case["answers"]) == (case["category"] == "insufficient")):
            raise ValueError(f"Invalid QA evidence for {case['id']}")
    return cases


def contact_sheet(visuals):
    # Keep both frames and the A/B-identifying labels in a single visual input.
    with (Image.open(BytesIO(base64.b64decode(visuals[0]))) as left,
          Image.open(BytesIO(base64.b64decode(visuals[1]))) as right,
          Image.new("RGB", (left.width + right.width, max(left.height, right.height))) as sheet):
        sheet.paste(left, (0, 0))
        sheet.paste(right, (left.width, 0))
        sheet.thumbnail((1280, 720))
        with BytesIO() as buffer:
            sheet.save(buffer, format="JPEG", quality=88)
            return base64.b64encode(buffer.getvalue()).decode("ascii")


def review_pair(service, case, frames, *, combined=False):
    start = monotonic()
    token = hint_deadline.set(start + service.cfg.auto_budget_seconds)
    try:
        visuals = [service._image_data(frame, number, max_size=(832, 468))
                   for number, frame in enumerate(frames, 1)]
        if combined:
            visuals = [contact_sheet(visuals)]
        layout = "Inspect the two labeled panels in the attached image." if combined else "Inspect both attached images."
        prompt = (
            f"{layout} IMAGE 1 is Ảnh A and IMAGE 2 is Ảnh B. Their order in the request "
            "does not establish real-world chronology. Use only visibly supported evidence. Answer briefly in "
            "Vietnamese, and describe what you see in both images in a short sentence. If the evidence is "
            "missing, the order cannot be inferred, or there is ambiguity, return status unclear and an empty "
            f"answer. Return JSON with status, evidence and answer. Question: {json.dumps(case['question'], ensure_ascii=False)}"
        )
        review = service._generate(prompt, FrameReview, visuals, num_ctx=4096, num_predict=240)
        value = review.model_dump()
        if not review.evidence.strip() or review.status != "supported" or QA_UNCERTAIN_ANSWER.search(review.answer.strip()):
            value.update(status="unclear", answer="")
        result = {"review": value}
    except TimeoutError:
        result = {"error": "timeout"}
    except (AutoAnswerError, OSError) as exc:
        result = {"error": str(exc)}
    finally:
        hint_deadline.reset(token)
    return {**result, "seconds": round(monotonic() - start, 3), "filenames": case["frames"]}


def summarize(rows):
    output = {}
    for mode in ("oracle_single", "retrieved_single", "oracle_pair", "oracle_contact_sheet"):
        selected = [row for row in rows if mode in row["runs"]]
        if not selected:
            continue
        output[mode] = {}
        for category in ("all", *GROUP_COUNTS):
            group = [row["runs"][mode] for row in selected if category in ("all", row["category"])]
            if not group:
                continue
            output[mode][category] = {"n": len(group), "outcomes": dict(Counter(row["outcome"] for row in group)),
                                      "p50_p95_success_seconds": percentiles([row["seconds"] for row in group
                                                                               if "review" in row])}
    return output


def run(client, service, cases, records, output, generation, mode="hybrid"):
    rows = []
    for case in cases:
        rankings = []
        for query, filename in zip(case["search"], case["frames"], strict=True):
            value = client.post("/api/search", json={"query": query, "k": 24, "mode": mode},
                                timeout=120).raise_for_status().json()
            if value["search_mode"] != mode or not value["results"]:
                raise ValueError("The local retrieval baseline is unavailable.")
            choices = value["results"]
            rank = next((i for i, result in enumerate(choices, 1) if result["filename"] == filename), None)
            rankings.append({"expected": filename, "top1": choices[0]["filename"], "evidence_rank": rank,
                             "search_id": value.get("search_id")})

        frame = case["frames"][0]
        retrieved = rankings[0]["top1"]
        oracle = run_request(client, records[frame], "QA", case["question"])
        observed = run_request(client, records[retrieved], "QA", case["question"]) if retrieved != frame else oracle
        runs = {"oracle_single": dict(oracle), "retrieved_single": dict(observed)}
        if len(case["frames"]) == 2:
            frames = [records[name] for name in case["frames"]]
            runs["oracle_pair"] = review_pair(service, case, frames)
            runs["oracle_contact_sheet"] = review_pair(service, case, frames, combined=True)
        for name, value in runs.items():
            answers = case["answers"] if name in ("oracle_pair", "oracle_contact_sheet") or len(case["frames"]) == 1 else []
            value["outcome"] = classify(value, answers)
        rows.append({"id": case["id"], "category": case["category"], "event_id": case["event_id"],
                     "question": case["question"], "answers": case["answers"], "evidence": case["evidence"],
                     "retrieval": rankings, "reused_same_single_result": retrieved == frame, "runs": runs})
        report = {"generation": generation, "model": service.model, "retrieval_mode": mode,
                  "state": "complete" if len(rows) == len(cases) else "running",
                  "summary": summarize(rows), "rows": rows}
        atomic_json(output, report)
        print(f"{case['id']} " + " ".join(f"{name}={result['outcome']}" for name, result in runs.items()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8004")
    parser.add_argument("--cases", type=Path, default=Path("evaluation/qa_castle24.jsonl"))
    parser.add_argument("--mode", choices=("hybrid", "siglip2_hybrid"), default="hybrid")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    url = urlparse(args.url)
    if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost"):
        parser.error("The benchmark only accepts a local Castle server.")
    cfg = load_config()
    index = SearchIndex(cfg)
    records = {row["filename"]: row for row in index.records if row["filename"] not in index.hidden_filenames}
    cases = load_cases(args.cases, records.keys())
    with httpx.Client(base_url=args.url, timeout=cfg.auto_budget_seconds + 8, trust_env=False) as client:
        status = client.get("/api/status").raise_for_status().json()
        generation = status["stats"]["generation"]
        if status["frame_review"].get("ollama") != OLLAMA_FRAME_MODEL or generation != index.stats["generation"]:
            raise ValueError("Local app has a different model or index generation.")
        service = AutoAnswer(cfg, provider="ollama", model=OLLAMA_FRAME_MODEL)
        try:
            run(client, service, cases, records, args.out, generation, args.mode)
        finally:
            service.close()


if __name__ == "__main__":
    main()
