"""Compare KIS retrieval with and without temporal evidence."""
import argparse
import asyncio
import json
import os
import re
import statistics
import time
from pathlib import Path

from .evaluate_kis_vi import rank_of, summary

ROOT = Path(__file__).resolve().parents[1]

# Offline annotations use only the visible hints, never the official image IDs.
WINDOWS = {
    "buổi sáng sớm hoặc tối muộn": [(300, 539, 60, .7), (1200, 1439, 60, .7)],
    "7 giờ tối": [(1140, 1199, 30, 1)], "3h chiều": [(900, 959, 30, 1)],
    "buổi sáng": [(360, 719, 60, .7)], "buổi chiều": [(780, 1079, 60, .7)],
    "buổi trưa": [(660, 779, 60, .7)],
    "buổi tối": [(1080, 1439, 60, .7)], "bữa sáng": [(360, 659, 60, .4)],
    "sau bữa ăn trưa": [(780, 1079, 60, .7)],
}
CONTEXT = {
    "sau đó anh áo xanh": ("after", "The man in the green shirt talks to a woman in white."),
    "sau khi ăn xong": ("before", "People eat a meal in the kitchen."),
    "sau đó thì có 1 người phụ nữ": ("after", "A woman helps the man cook in the kitchen."),
    "trước đó": ("before", "A man in a grey shirt holds a teapot."),
    "sau đó có thêm": ("after", "Three men stand and talk in the kitchen."),
    "sau bữa ăn trưa": ("before", "People have lunch in the kitchen."),
    "vừa được lau chùi": ("before", "A person wipes a red and white teapot."),
    "sau đó anh ấy cắt": ("after", "A man cuts the pineapple."),
    "sau đó người áo xanh đi về phía dãy ghế đỏ": ("after", "The man in a blue shirt walks towards the red seats."),
    "sau đó người áo xanh đứng dậy cạnh bếp đen": ("after", "The man in blue stands up next to the black stove."),
}
BOUNDARIES = {
    "bức ảnh cuối cùng trong sự kiện": ("last", "A man washes dishes at the kitchen sink."),
    "tấm hình cuối cùng tôi thấy": ("last", "The orange plate of cheese is on the counter."),
    "ảnh đầu tiên trên bàn trà": ("first", "The red and white teapot is on the tea table beside a tea packet."),
}


def offline_plan(query):
    from backend.app.schemas import SearchPlan, TemporalQuery

    clock_hint = re.search(r" Lúc đó khoảng (1[0-2]|[1-9]) giờ( rưỡi)? (sáng|chiều|tối)\.$",
                           query, re.IGNORECASE)
    if clock_hint:
        hour, half, period = clock_hint.groups()
        minute = 60 * (int(hour) % 12 + 12 * (period.casefold() != "sáng")) + (30 if half else 0)
        temporal = TemporalQuery(time_windows=[{"start_minute": (minute - 15) % 1440,
                                                "end_minute": (minute + 15) % 1440,
                                                "sigma_minutes": 30, "weight": 1}])
        return SearchPlan(global_query_en=query[:clock_hint.start()], detail_queries_en=[], temporal=temporal)

    visible = query.casefold()
    clock = next((windows for cue, windows in WINDOWS.items() if cue in visible), [])
    context = [{"direction": direction, "description_en": description}
               for cue, (direction, description) in CONTEXT.items() if cue in visible]
    boundary = next(({"position": position, "description_en": description}
                     for cue, (position, description) in BOUNDARIES.items() if cue in visible), None)
    temporal = TemporalQuery(time_windows=[dict(zip(
        ("start_minute", "end_minute", "sigma_minutes", "weight"), window)) for window in clock],
        context=context, boundary=boundary)
    scene = re.sub(r"(?i)(?:lúc đó (?:là )?|đó là )?(?:vào |khoảng )?(?:"
                   + "|".join(WINDOWS) + r")", "", query)
    scene = re.sub(r"(?i)\b(?:trước đó|sau đó)\b[^.?!]*[.?!]?", "", scene)
    scene = re.sub(r"(?i)(?:sau khi ăn xong|\(ảnh đầu tiên trên bàn trà\)|vừa được lau chùi)", "", scene)
    scene = re.sub(r"(?i)(?:đó là (?:tấm hình|bức ảnh) cuối cùng)[^.?!]*[.?!]?", "", scene)
    scene = re.sub(r"\s+([.?!,])", r"\1", scene)
    return SearchPlan(global_query_en=scene.strip(" .,!") or query, detail_queries_en=[],
                      temporal=temporal if temporal else None)


def contest_cases(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    for task in data["template"]["tasks"]:
        if task["taskGroup"].upper() != "KIS":
            continue
        targets = sorted({target["item"]["location"] for target in task["targets"]})
        for hint in task["hints"]:
            yield {"id": task["name"], "start": hint["start"], "query": hint["description"],
                   "ground_truth": targets}


def metrics(rows):
    result = {}
    for name in ("before", "after"):
        ranks = [row[name]["rank"] for row in rows]
        timings = sorted(row[name]["ms"] for row in rows)
        ranks_100 = [row[name]["rank_100"] for row in rows if "rank_100" in row[name]]
        retrieval = summary(ranks)
        result[name] = {
            **retrieval, "Hit@10": retrieval["R@10"], "Hit@50": retrieval["R@50"],
            "Hit@100": (round(sum(rank is not None for rank in ranks_100) / len(rows), 3)
                        if len(ranks_100) == len(rows) else None),
            "ms_p50": round(statistics.median(timings), 1),
            "ms_p95": round(statistics.quantiles(timings, n=20, method="inclusive")[18]
                            if len(timings) > 1 else timings[0], 1),
        }
    return result


def filter_comparison(rows):
    paired = [row for row in rows if all(
        row[side].get("verification", {}).get("checked_ids")
        and not row[side]["verification"]["errors"]
        and "raw_rank_100" in row[side] for side in ("before", "after"))]
    variants = []
    for side in ("before", "after"):
        for filtered in (False, True):
            if not paired:
                continue
            ranks = [row[side]["rank" if filtered else "raw_rank"] for row in paired]
            found_100 = sum(row[side]["rank_100" if filtered else "raw_rank_100"] is not None
                            for row in paired)
            scores = summary(ranks)
            variants.append({"time_enabled": side == "after", "llm_filter": filtered,
                             "Hit@10": scores["R@10"], "Hit@50": scores["R@50"],
                             "Hit@100": round(found_100 / len(paired), 3)})
    return {"n_paired": len(paired), "variants": variants}


def quota_error(errors):
    return any("429" in error or "quota" in error.casefold() for error in errors)


async def evaluate(args):
    # On Windows the local PyTorch runtime initializes OpenMP before FAISS.
    import torch

    from backend.app.config import Settings
    from backend.app.query_plan_cache import QueryPlanCache
    from backend.app.schemas import SearchPlan
    from backend.app.search import SearchEngine
    from backend.app.search_plan import SearchPlanner

    settings = Settings()
    plan_store = QueryPlanCache()
    planners = {} if args.offline else {
        "before": SearchPlanner(settings, temporal=False, plan_store=plan_store),
        "after": SearchPlanner(settings, temporal=True, plan_store=plan_store)}
    engine = SearchEngine(settings)
    verifier = None
    qa_service = None
    if args.verify_images:
        from backend.app.qa import QAService
        from backend.app.search_verify import SearchVerifier

        qa_service = QAService(settings, engine)
        verifier = SearchVerifier(settings, qa_service, engine)
        if not verifier.ready():
            await qa_service.aclose()
            raise RuntimeError("The configured verifier is unavailable")
    replay = {}
    if args.plans_from:
        source = json.loads(args.plans_from.read_text(encoding="utf-8"))
        replay = {(row["id"], row["start"], row["query"]): row for row in source["results"]}
    results = []
    if args.dataset:
        data = json.loads(args.dataset.read_text(encoding="utf-8"))
        cases = [dict(case, start=0) for case in data["queries"][:args.limit]]
    else:
        cases = list(contest_cases(args.contest))[:args.limit]
    report = {"cases_expected": len(cases), "frames": engine.num_images, "device": str(engine.device),
              "encoder": settings.embed_model_name, "torch_threads": torch.get_num_threads(),
              "method": "offline annotated time, same scene and whole-image ranker" if args.offline else "LLM KIS",
              "verification_images": args.verify_images or 0,
              "index_version": getattr(engine.region_index, "version", None),
              "candidate_k": settings.search_candidate_k, "original_weight": settings.search_original_weight,
              "region_threshold": settings.search_region_threshold, "region_weight": settings.search_region_weight,
              "metadata_weight": settings.search_metadata_weight, "results": results, "summary": {}, "errors": []}
    report.update({"dataset": str(args.dataset or args.contest), "event_window_s": settings.search_event_window_s,
                   "one_per_event": settings.search_one_per_event})
    if planners:
        report["planner"] = {"provider": planners["before"].provider, "model": planners["before"].model}
    if args.resume and args.output.exists():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if (args.dataset or args.limit is not None) and any(
            previous.get(field) != report[field] for field in ("dataset", "cases_expected")
        ):
            raise ValueError("Cannot resume with a different dataset or case count")
        for field in ("method", "verification_images", "index_version", "candidate_k",
                      "original_weight", "region_threshold", "region_weight", "metadata_weight"):
            if previous[field] != report[field]:
                raise ValueError(f"Cannot resume with a different {field}")
        for row in previous["results"]:
            if verifier and any("visible_count" not in row[name]
                                or row[name].get("verification", {}).get("errors") for name in ("before", "after")):
                replay[(row["id"], row["start"], row["query"])] = row
            else:
                results.append(row)
    complete = {(row["id"], row["start"], row["query"]) for row in results}
    cases = [case for case in cases if (case["id"], case["start"], case["query"]) not in complete]

    async def compare(case):
        row = dict(case)
        saved = replay.get((case["id"], case["start"], case["query"]))
        for name in ("before", "after"):
            started = time.perf_counter()
            if (saved is not None and "visible_count" in saved[name] and saved[name].get("verification")
                    and not saved[name]["verification"]["errors"]):
                row[name] = saved[name]
                await extend_rank(case, name, row[name])
                continue
            if saved is not None:
                plan = SearchPlan.model_validate(saved[name]["plan"])
                if name == "after" and not plan.temporal:
                    plan = SearchPlan.model_validate(saved["before"]["plan"])
            else:
                plan = offline_plan(case["query"]) if args.offline else await planners[name].plan(case["query"], "auto")
            temporal = plan.temporal if name == "after" else None
            found, _, mode, *_ = await engine.search_demo(
                plan.global_query_en, 50 if verifier else 100, plan.detail_queries_en, "clip_region", plan.conditions,
                original="" if args.offline else case["query"], temporal=temporal,
            )
            ids = [item["id"] for item in found]
            row[name] = {
                "rank": rank_of(ids[:50], case), "ms": round(1000 * (time.perf_counter() - started), 2),
                "top10": ids[:10], "plan": plan.model_dump(exclude_none=True), "search_mode": mode,
                "evidence": {item["id"]: item["temporal_evidence"] for item in found[:10]
                             if item.get("temporal_evidence")},
            }
            if not verifier:
                row[name].update(rank_100=rank_of(ids, case), top100=ids)
            if verifier and ids:
                verified = await verifier.verify(plan.global_query_en, plan.detail_queries_en, plan.conditions,
                                                 ids, "vi", limit=args.verify_images)
                if verified["errors"]:
                    if quota_error(verified["errors"]):
                        await asyncio.sleep(20)
                    retry = await verifier.verify(plan.global_query_en, plan.detail_queries_en, plan.conditions,
                                                  ids, "vi", limit=args.verify_images)
                    if not retry["errors"] or len(retry["checked_ids"]) > len(verified["checked_ids"]):
                        verified = retry
                verdicts = verified["verdicts"]
                matches = {image_id: verdict["match"] for image_id, verdict in verdicts.items()}
                verified_ids = sorted((image_id for image_id in ids if matches.get(image_id) != "no"),
                                      key=lambda image_id: matches.get(image_id) != "yes")
                row[name].update({
                    "rank": rank_of(verified_ids, case), "raw_rank": rank_of(ids, case),
                    "visible_count": len(verified_ids),
                    "hidden_correct": [image_id for image_id in ids
                                       if matches.get(image_id) == "no" and image_id in case["ground_truth"]],
                    "top10": verified_ids[:10], "ms": round(1000 * (time.perf_counter() - started), 2),
                    "verification": {key: verified[key] for key in ("checked_ids", "errors", "took_ms")},
                })
            await extend_rank(case, name, row[name])
        return row

    async def extend_rank(case, name, result):
        filtered = "visible_count" in result
        if "rank_100" in result and (not filtered or "raw_rank_100" in result):
            return
        if result["rank"] is not None and (not filtered or result["raw_rank"] is not None):
            result["rank_100"] = result["rank"]
            if filtered:
                result["raw_rank_100"] = result["raw_rank"]
            return
        plan = SearchPlan.model_validate(result["plan"])
        original = "" if args.offline else case["query"]
        temporal = plan.temporal if name == "after" else None
        shortlist, *_ = await engine.search_demo(plan.global_query_en, 50, plan.detail_queries_en, "clip_region",
                                                plan.conditions, original=original, temporal=temporal)
        extended, *_ = await engine.search_demo(plan.global_query_en, 100, plan.detail_queries_en, "clip_region",
                                               plan.conditions, original=original, temporal=temporal)
        listed = {item["id"] for item in shortlist}
        tail = [item["id"] for item in extended if item["id"] not in listed][:50]
        rank = rank_of(tail, case)
        result["rank_100"] = result["rank"] or (
            result.get("visible_count", len(shortlist)) + rank if rank is not None else None)
        if filtered:
            result["raw_rank_100"] = result["raw_rank"] or (len(shortlist) + rank if rank is not None else None)

    def save_report():
        groups = {"all": results,
                  "with_time": [item for item in results if item["after"]["plan"].get("temporal")],
                  "without_time": [item for item in results if not item["after"]["plan"].get("temporal")]}
        report["summary"] = {name: {"n": len(rows), **metrics(rows)} for name, rows in groups.items() if rows}
        if verifier:
            report["filter_comparison"] = {name: filter_comparison(rows) for name, rows in groups.items()}
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(args.output)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        for row in results:
            for name in ("before", "after"):
                await extend_rank(row, name, row[name])
        if results:
            save_report()
        consecutive_quota_batches = 0
        for offset in range(0, len(cases), args.jobs):
            batch = cases[offset:offset + args.jobs]
            rows = await asyncio.gather(*(compare(case) for case in batch), return_exceptions=True)
            batch_quota = False
            for case, row in zip(batch, rows):
                if isinstance(row, Exception):
                    batch_quota |= quota_error([str(row)]) or "hết lượt" in str(row)
                    report["errors"].append({"id": case["id"], "start": case["start"], "error": str(row)})
                    print(case["id"], case["start"], type(row).__name__, str(row), flush=True)
                    continue
                results.append(row)
                batch_quota |= any(quota_error(row[side].get("verification", {}).get("errors", []))
                                   for side in ("before", "after"))
                print(case["id"], case["start"], row["before"]["rank"], row["after"]["rank"], flush=True)
            consecutive_quota_batches = consecutive_quota_batches + 1 if batch_quota else 0
            if consecutive_quota_batches >= 2:
                report["stopped"] = "Gemini quota persisted after retry"
            save_report()
            if report.get("stopped"):
                break
    finally:
        for planner in planners.values():
            await planner.aclose()
        if qa_service:
            await qa_service.aclose()


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--contest", type=Path, default=ROOT.parent / "final_exam_kis_qa/Thi Chinh Thuc.json")
    source.add_argument("--dataset", type=Path, help="KIS benchmark with query and ground_truth fields.")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N input cases.")
    parser.add_argument("--output", type=Path, default=ROOT / "output/evaluation/kis-temporal-contest.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", dest="offline", action="store_true", default=True,
                      help="Use scene text and time annotations locally (default).")
    mode.add_argument("--live-planner", dest="offline", action="store_false",
                      help="Use the configured provider to request original and temporal plans.")
    parser.add_argument("--verify-images", type=int, choices=range(1, 17), metavar="N",
                        help="Run the KIS image verifier with a limit of N images per search.")
    parser.add_argument("--plans-from", type=Path, help="Replay matched plans from an existing report.")
    parser.add_argument("--resume", action="store_true", help="Keep finished cases from the output report.")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1, metavar="N")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.offline and args.verify_images:
        parser.error("--verify-images needs --live-planner")
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ.setdefault("EMBED_MODEL_NAME", "ViT-SO400M-16-SigLIP2-384")
    os.environ.setdefault("EMBED_PRETRAINED", "webli")
    os.environ.setdefault("SEARCH_REGION_THRESHOLD", "0.1088")
    os.environ.setdefault("IMAGE_METADATA_DIR", str(ROOT / "runtime-data/image-metadata"))
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    asyncio.run(evaluate(args))


if __name__ == "__main__":
    main()
