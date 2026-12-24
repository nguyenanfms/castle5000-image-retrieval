"""Evaluate single-image QA and end-to-end Retrieval QA on a benchmark JSON file.

Reports:
- Single-image QA: answerable accuracy (normalized Exact Match), answer coverage,
  abstention accuracy on unanswerable questions, ambiguity detection, valid citation rate,
  unsupported answer rate, latency p50/p95, and breakdowns by language and question_type.
- Retrieval QA: Recall@5 and Recall@10 (separating global vs region and raw vs planned query)
  alongside end-to-end QA accuracy.
- Enforces benchmark hygiene: verifies corpus IDs and checks that no image_group leaks
  across dev and test splits.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app.config import Settings  # noqa: E402
from app.qa import QAService  # noqa: E402
from app.qa_client import BaseQAClient, MockQAClient, ModelOutput, create_qa_client  # noqa: E402
from app.qa_evidence import EvidenceInput  # noqa: E402
from app.qa_query import QAQueryPlanner  # noqa: E402
from app.schemas import QARequest  # noqa: E402
from app.search import SearchEngine  # noqa: E402

_NUMBER_WORDS: dict[str, str] = {
    "không": "0",
    "zero": "0",
    "một": "1",
    "one": "1",
    "hai": "2",
    "two": "2",
    "ba": "3",
    "three": "3",
    "bốn": "4",
    "four": "4",
    "năm": "5",
    "five": "5",
    "sáu": "6",
    "six": "6",
    "bảy": "7",
    "seven": "7",
    "tám": "8",
    "eight": "8",
    "chín": "9",
    "nine": "9",
    "mười": "10",
    "ten": "10",
}


def normalize_eval_answer(text: str | None) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text).casefold().strip()
    s = re.sub(r"^[\s.,;:!?\"'()\[\]\-–—]+|[\s.,;:!?\"'()\[\]\-–—]+$", "", s)
    s = re.sub(r"\s+", " ", s)
    return _NUMBER_WORDS.get(s, s)


def is_answer_match(predicted: str | None, accepted_answers: list[str]) -> bool:
    norm_pred = normalize_eval_answer(predicted)
    if not norm_pred:
        return False
    for acc in accepted_answers:
        norm_acc = normalize_eval_answer(acc)
        if not norm_acc:
            continue
        if norm_pred == norm_acc:
            return True
    return False


def percentile(values: list[int | float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def validate_benchmark(items: list[dict[str, Any]], valid_ids: set[str]) -> None:
    if not items:
        raise ValueError("Benchmark rỗng")
    required = {
        "id",
        "split",
        "image_group",
        "mode",
        "question",
        "language",
        "evidence_image_ids",
        "accepted_answers",
        "answerability",
        "question_type",
    }
    dev_groups: set[str] = set()
    test_groups: set[str] = set()
    seen_ids: set[str] = set()

    for item in items:
        missing = required - set(item.keys())
        if missing:
            raise ValueError(f"Mẫu {item.get('id')!r} thiếu trường: {sorted(missing)}")
        qid = item["id"]
        if qid in seen_ids:
            raise ValueError(f"Trùng ID câu hỏi trong benchmark: {qid}")
        seen_ids.add(qid)

        for img_id in item.get("evidence_image_ids", []):
            if img_id not in valid_ids:
                raise ValueError(f"Mẫu {qid}: ảnh {img_id!r} không thuộc corpus ids.json")

        split = item["split"]
        grp = item["image_group"]
        if split == "dev":
            dev_groups.add(grp)
        elif split == "test":
            test_groups.add(grp)
        else:
            raise ValueError(f"Mẫu {qid}: split không hợp lệ {split!r}")

    leaked = dev_groups & test_groups
    if leaked:
        raise ValueError(f"Rò rỉ image_group giữa dev và test: {sorted(leaked)}")


def build_oracle_mock_client(items: list[dict[str, Any]]) -> MockQAClient:
    """Create a mock VLM client that uses benchmark annotations for offline pipeline verification."""
    by_q: dict[str, dict[str, Any]] = {
        unicodedata.normalize("NFC", it["question"]).strip(): it for it in items
    }

    def responder(
        question: str,
        language: str,
        evidence: list[EvidenceInput],
        deadline: float,
    ) -> ModelOutput:
        norm_q = unicodedata.normalize("NFC", question).strip()
        primary = evidence[0]
        spec = by_q.get(norm_q)
        if spec is None:
            return ModelOutput(
                context_match="yes",
                answerability="insufficient",
                answer=None,
                evidence_ids=[primary.evidence_id],
                reason_code="not_visible",
            )
        target_imgs = set(spec.get("evidence_image_ids", []))
        if target_imgs and primary.image_id not in target_imgs:
            return ModelOutput(
                context_match="no",
                answerability="insufficient",
                answer=None,
                evidence_ids=[primary.evidence_id],
                reason_code="no_relevant_image",
            )
        ans_type = spec["answerability"]
        if ans_type == "insufficient":
            return ModelOutput(
                context_match="yes",
                answerability="insufficient",
                answer=None,
                evidence_ids=[primary.evidence_id],
                reason_code="not_visible",
            )
        if ans_type == "ambiguous":
            return ModelOutput(
                context_match="yes",
                answerability="ambiguous",
                answer=None,
                evidence_ids=[primary.evidence_id],
                reason_code="multiple_subjects",
                clarification="Multiple interpretations",
            )
        accepted = spec.get("accepted_answers") or ["yes"]
        return ModelOutput(
            context_match="yes",
            answerability="answerable",
            answer=accepted[0],
            evidence_ids=[primary.evidence_id],
            reason_code=None,
        )

    return MockQAClient(model_version="oracle-mock-v1", responder=responder, ready=True)


def _compute_group_metrics(rows: list[dict[str, Any]], valid_ids: set[str]) -> dict[str, Any]:
    if not rows:
        return {
            "count": 0,
            "answerable_count": 0,
            "answerable_accuracy": 0.0,
            "answer_coverage": 0.0,
            "insufficient_count": 0,
            "abstention_accuracy": 0.0,
            "ambiguous_count": 0,
            "ambiguity_accuracy": 0.0,
            "valid_citation_rate": 0.0,
            "unsupported_answer_rate": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
        }

    answerable_rows = [r for r in rows if r["expected_answerability"] == "answerable"]
    insufficient_rows = [r for r in rows if r["expected_answerability"] == "insufficient"]
    ambiguous_rows = [r for r in rows if r["expected_answerability"] == "ambiguous"]
    answered_rows = [r for r in rows if r["predicted_status"] == "answered"]

    latencies = [r["took_ms"] for r in rows]

    valid_citations = sum(1 for r in rows if r["citation_valid"])
    unsupported_answers = sum(1 for r in answered_rows if not r["evidence_supported"])

    return {
        "count": len(rows),
        "answerable_count": len(answerable_rows),
        "answerable_accuracy": round(
            sum(1 for r in answerable_rows if r["answer_correct"]) / len(answerable_rows), 4
        )
        if answerable_rows
        else 0.0,
        "answer_coverage": round(
            sum(1 for r in answerable_rows if r["predicted_status"] == "answered")
            / len(answerable_rows),
            4,
        )
        if answerable_rows
        else 0.0,
        "insufficient_count": len(insufficient_rows),
        "abstention_accuracy": round(
            sum(1 for r in insufficient_rows if r["predicted_status"] == "insufficient_evidence")
            / len(insufficient_rows),
            4,
        )
        if insufficient_rows
        else 0.0,
        "ambiguous_count": len(ambiguous_rows),
        "ambiguity_accuracy": round(
            sum(1 for r in ambiguous_rows if r["predicted_status"] == "ambiguous")
            / len(ambiguous_rows),
            4,
        )
        if ambiguous_rows
        else 0.0,
        "valid_citation_rate": round(valid_citations / len(rows), 4),
        "unsupported_answer_rate": round(unsupported_answers / len(answered_rows), 4)
        if answered_rows
        else 0.0,
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
    }


async def run_evaluation(
    benchmark_path: Path,
    output_path: Path,
    split_filter: str = "all",
    mode_filter: str = "all",
    use_mock_oracle: bool = False,
    strategy: str = "verified_early_stop",
) -> dict[str, Any]:
    settings = Settings(
        qa_enabled=True,
        qa_retrieval_enabled=True,
        qa_retrieval_strategy=strategy,  # type: ignore[arg-type]
    )
    engine = SearchEngine(settings)
    metadata_store = engine.image_metadata
    raw_items: list[dict[str, Any]] = json.loads(benchmark_path.read_text(encoding="utf-8"))
    validate_benchmark(raw_items, engine.vector_index.id_set)

    filtered = [
        it
        for it in raw_items
        if (split_filter == "all" or it["split"] == split_filter)
        and (mode_filter == "all" or it["mode"] == mode_filter)
    ]

    client: BaseQAClient = (
        build_oracle_mock_client(raw_items) if use_mock_oracle else create_qa_client(settings)
    )
    planner = QAQueryPlanner()
    qa_service = QAService(
        settings=settings,
        search_engine=engine,
        metadata_store=metadata_store,
        client=client,
        query_planner=planner,
    )

    single_rows: list[dict[str, Any]] = []
    retrieval_rows: list[dict[str, Any]] = []

    try:
        for item in filtered:
            mode = item["mode"]
            q = item["question"]
            lang = item["language"]
            expected_ans = item["answerability"]
            accepted = item.get("accepted_answers", [])
            expected_ev = set(item.get("evidence_image_ids", []))

            if mode == "selected_image":
                img_id = item["evidence_image_ids"][0]
                req = QARequest(
                    mode="selected_image",
                    question=q,
                    image_id=img_id,
                    answer_language=lang,
                )
                qa_service.cache.clear()
                resp = await qa_service.answer(req)
                cited_ids = [e.image_id for e in resp.evidence]
                citation_valid = all(cid in engine.vector_index.id_set for cid in cited_ids)
                evidence_supported = citation_valid and bool(set(cited_ids) & expected_ev)
                answer_correct = (
                    resp.status == "answered"
                    and expected_ans == "answerable"
                    and is_answer_match(resp.answer, accepted)
                    and evidence_supported
                )
                single_rows.append(
                    {
                        "id": item["id"],
                        "split": item["split"],
                        "language": lang,
                        "question_type": item["question_type"],
                        "question": q,
                        "image_id": img_id,
                        "expected_answerability": expected_ans,
                        "accepted_answers": accepted,
                        "predicted_status": resp.status,
                        "predicted_answer": resp.answer,
                        "reason_code": resp.reason_code,
                        "cited_image_ids": cited_ids,
                        "citation_valid": citation_valid,
                        "evidence_supported": evidence_supported,
                        "answer_correct": answer_correct,
                        "took_ms": resp.took_ms,
                    }
                )
            elif mode == "retrieval_qa":
                plan = planner.plan(q, item.get("retrieval_query"))
                retrieval_metrics: dict[str, Any] = {
                    "planned_query": plan.search_query,
                    "sufficient_context": plan.sufficient_context,
                }
                if plan.sufficient_context and expected_ev:
                    engine._cache.clear()
                    glob_res, _ = await engine.search(plan.search_query, 10, [])
                    glob_ids = [r["id"] for r in glob_res]
                    engine._cache.clear()
                    reg_res, _ = await engine.search(plan.search_query, 10, plan.detail_queries)
                    reg_ids = [r["id"] for r in reg_res]
                    retrieval_metrics["global_recall5"] = int(bool(set(glob_ids[:5]) & expected_ev))
                    retrieval_metrics["global_recall10"] = int(bool(set(glob_ids[:10]) & expected_ev))
                    retrieval_metrics["region_recall5"] = int(bool(set(reg_ids[:5]) & expected_ev))
                    retrieval_metrics["region_recall10"] = int(bool(set(reg_ids[:10]) & expected_ev))
                else:
                    retrieval_metrics["global_recall5"] = 0
                    retrieval_metrics["global_recall10"] = 0
                    retrieval_metrics["region_recall5"] = 0
                    retrieval_metrics["region_recall10"] = 0

                req = QARequest(
                    mode="retrieval_qa",
                    question=q,
                    retrieval_query=item.get("retrieval_query"),
                    answer_language=lang,
                )
                qa_service.cache.clear()
                resp = await qa_service.answer(req)
                cited_ids = [e.image_id for e in resp.evidence]
                citation_valid = all(cid in engine.vector_index.id_set for cid in cited_ids)
                evidence_supported = citation_valid and (
                    not expected_ev or bool(set(cited_ids) & expected_ev)
                )
                if expected_ans == "answerable":
                    e2e_correct = (
                        resp.status == "answered"
                        and is_answer_match(resp.answer, accepted)
                        and evidence_supported
                    )
                elif expected_ans == "insufficient":
                    e2e_correct = resp.status == "insufficient_evidence"
                else:
                    e2e_correct = resp.status == "ambiguous"

                retrieval_rows.append(
                    {
                        "id": item["id"],
                        "split": item["split"],
                        "language": lang,
                        "question_type": item["question_type"],
                        "question": q,
                        "retrieval_query": item.get("retrieval_query"),
                        "expected_answerability": expected_ans,
                        "expected_evidence_ids": sorted(expected_ev),
                        "predicted_status": resp.status,
                        "predicted_answer": resp.answer,
                        "reason_code": resp.reason_code,
                        "cited_image_ids": cited_ids,
                        "citation_valid": citation_valid,
                        "evidence_supported": evidence_supported,
                        "answer_correct": e2e_correct,
                        "searched_count": resp.searched_count,
                        "examined_count": resp.examined_count,
                        "partial": resp.partial,
                        "took_ms": resp.took_ms,
                        **retrieval_metrics,
                    }
                )
    finally:
        await qa_service.aclose()

    by_language = {
        lang: _compute_group_metrics(
            [r for r in single_rows if r["language"] == lang], engine.vector_index.id_set
        )
        for lang in ("vi", "en")
    }
    q_types = sorted({r["question_type"] for r in single_rows})
    by_qtype = {
        qt: _compute_group_metrics(
            [r for r in single_rows if r["question_type"] == qt], engine.vector_index.id_set
        )
        for qt in q_types
    }

    ret_with_ev = [r for r in retrieval_rows if r["expected_evidence_ids"]]
    retrieval_summary = {
        "count": len(retrieval_rows),
        "global_recall5": round(
            sum(r["global_recall5"] for r in ret_with_ev) / len(ret_with_ev), 4
        )
        if ret_with_ev
        else 0.0,
        "global_recall10": round(
            sum(r["global_recall10"] for r in ret_with_ev) / len(ret_with_ev), 4
        )
        if ret_with_ev
        else 0.0,
        "region_recall5": round(
            sum(r["region_recall5"] for r in ret_with_ev) / len(ret_with_ev), 4
        )
        if ret_with_ev
        else 0.0,
        "region_recall10": round(
            sum(r["region_recall10"] for r in ret_with_ev) / len(ret_with_ev), 4
        )
        if ret_with_ev
        else 0.0,
        "end_to_end_accuracy": round(
            sum(1 for r in retrieval_rows if r["answer_correct"]) / len(retrieval_rows), 4
        )
        if retrieval_rows
        else 0.0,
        "p50_ms": percentile([r["took_ms"] for r in retrieval_rows], 50),
        "p95_ms": percentile([r["took_ms"] for r in retrieval_rows], 95),
    }

    report = {
        "model_version": client.model_version,
        "prompt_version": settings.qa_prompt_version,
        "region_ready": engine.region_index is not None,
        "split_filter": split_filter,
        "mode_filter": mode_filter,
        "selected_image_summary": _compute_group_metrics(single_rows, engine.vector_index.id_set),
        "selected_image_by_language": by_language,
        "selected_image_by_question_type": by_qtype,
        "retrieval_qa_summary": retrieval_summary,
        "selected_image_questions": single_rows,
        "retrieval_qa_questions": retrieval_rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "benchmark",
        type=Path,
        nargs="?",
        default=ROOT / "data" / "qa_benchmark_sample.json",
        help="Path to QA benchmark JSON file",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output report JSON path")
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all")
    parser.add_argument("--mode", choices=["all", "selected_image", "retrieval_qa"], default="all")
    parser.add_argument(
        "--mock-oracle",
        action="store_true",
        help="Use deterministic benchmark-guided mock VLM to test evaluation harness offline",
    )
    parser.add_argument(
        "--strategy",
        choices=["verified_early_stop", "consensus"],
        default="verified_early_stop",
        help="Retrieval QA candidate evaluation strategy",
    )
    args = parser.parse_args()

    report = await run_evaluation(
        benchmark_path=args.benchmark,
        output_path=args.output,
        split_filter=args.split,
        mode_filter=args.mode,
        use_mock_oracle=args.mock_oracle,
        strategy=args.strategy,
    )
    print(
        json.dumps(
            {
                "selected_image_summary": report["selected_image_summary"],
                "retrieval_qa_summary": report["retrieval_qa_summary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
