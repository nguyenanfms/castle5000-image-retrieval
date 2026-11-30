"""Compare Castle search logs with a CSV of official image IDs."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path, PurePosixPath


SELECTORS = ("task_id", "task_name", "task_ref", "search_id")
TOP_K = (5, 20, 24, 60, 100, 200)
TASK_FIELDS = ("mode", "evaluation", "task_id", "task_name", "task_ref", "task_kind")
QUERY_FIELDS = ("time", "search_id", *TASK_FIELDS, "source", "type", "query", "hint",
                "image_key", "batch", "hour", "search_mode", "index_generation",
                "took_ms", "status_code", "requested_k", "returned", "outcome",
                "rank", "matched_item_name", "matched_filename")
SUMMARY_FIELDS = (*TASK_FIELDS, "search_id", "searches", "errors", "outcome", "best_rank",
                  "first_hit_search", "first_hit_time", "first_hit_seconds", "max_returned",
                  *(f"hit_at_{k}" for k in TOP_K))


def image_id(value):
    path = PurePosixPath(value.strip().replace("\\", "/").casefold())
    return str(path.with_suffix("")) if path.suffix in (".jpg", ".jpeg", ".png", ".webp") else str(path)


def load_answers(path):
    answers = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        headers = rows.fieldnames or []
        if "image_id" not in headers or not set(SELECTORS).intersection(headers):
            raise ValueError(f"{path}: cần cột image_id và một cột trong {', '.join(SELECTORS)}.")
        for row in rows:
            selectors = [(field, (row.get(field) or "").strip()) for field in SELECTORS]
            selectors = [(field, value) for field, value in selectors if value]
            value = (row.get("image_id") or "").strip()
            if len(selectors) != 1 or not value:
                raise ValueError(f"{path}:{rows.line_num}: cần một mã ảnh và đúng một mã đối chiếu.")
            field, selector = selectors[0]
            answers[field, selector, (row.get("evaluation") or "").strip()].add(image_id(value))
    if not answers:
        raise ValueError(f"{path}: chưa có đáp án.")
    return answers


def read_events(paths, mode):
    events = {}
    for path in paths:
        with path.open(encoding="utf-8-sig") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                    if not isinstance(event, dict) or event.get("schema_version") != 1:
                        raise ValueError("schema log không được hỗ trợ")
                    if not mode or event["mode"] == mode:
                        events.setdefault(event["search_id"], event)
                except (ValueError, KeyError) as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
    if not events:
        raise ValueError("Không có lượt tìm trong các file và chế độ đã chọn.")
    return sorted(events.values(), key=lambda event: event["time"])


def score_event(event, answers):
    expected = set()
    for field in SELECTORS:
        value = event.get(field)
        if value is not None:
            for evaluation in ("", event["evaluation"]):
                expected.update(answers.get((field, str(value), evaluation), ()))

    results = event["results"]
    hit = None
    if event["status_code"] != 200:
        outcome = "error"
    elif not expected:
        outcome = "unmapped"
    else:
        for result in results:
            labels = (result["item_name"], result["filename"], result["key"],
                      f"{result['batch']}/{result['filename']}")
            if any(label and image_id(label) in expected for label in labels):
                hit = result
                break
        outcome = "hit" if hit else "miss"
    return {
        **{field: event.get(field) for field in QUERY_FIELDS},
        **event["filters"], "returned": len(results), "outcome": outcome,
        "rank": hit["rank"] if hit else None, "matched_item_name": hit["item_name"] if hit else None,
        "matched_filename": hit["filename"] if hit else None,
    }


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        task = row["task_ref"] or row["search_id"]
        groups[row["mode"], row["evaluation"], task].append(row)
    for group in groups.values():
        first = group[0]
        hits = [(i, row) for i, row in enumerate(group, 1) if row["outcome"] == "hit"]
        best = min((row["rank"] for _, row in hits), default=None)
        first_hit_search, first_hit = hits[0] if hits else (None, None)
        resolved = [row for row in group if row["outcome"] in ("hit", "miss")]
        if hits:
            outcome = "hit"
        elif resolved:
            outcome = "miss"
        else:
            outcome = "unmapped" if any(row["outcome"] == "unmapped" for row in group) else "error"
        yield {
            **{field: first[field] for field in TASK_FIELDS},
            "search_id": first["search_id"] if not first["task_ref"] else None,
            "searches": len(group), "errors": sum(row["outcome"] == "error" for row in group),
            "outcome": outcome, "best_rank": best, "first_hit_search": first_hit_search,
            "first_hit_time": first_hit["time"] if first_hit else None,
            "first_hit_seconds": round((datetime.fromisoformat(first_hit["time"]) -
                                        datetime.fromisoformat(first["time"])).total_seconds(), 3) if first_hit else None,
            "max_returned": max(row["returned"] for row in group),
            **{f"hit_at_{k}": 1 if best is not None and best <= k else
               0 if resolved and len(resolved) == len(group) and
               all(row["requested_k"] >= k for row in resolved) else None
               for k in TOP_K},
        }


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            # Excel should treat copied query text and identifiers as text, even if they start with a formula.
            writer.writerow({field: "'" + value if isinstance(value, str) and
                             value.lstrip().startswith(("=", "+", "-", "@")) else value
                             for field, value in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, nargs="+", required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Thư mục xuất searches.csv và tasks.csv")
    parser.add_argument("--mode", choices=("real", "mock", "local"))
    args = parser.parse_args()
    try:
        answers = load_answers(args.answers)
        rows = [score_event(event, answers) for event in read_events(args.logs, args.mode)]
        summary = list(summarize(rows))
        args.out.mkdir(parents=True, exist_ok=True)
        write_csv(args.out / "searches.csv", QUERY_FIELDS, rows)
        write_csv(args.out / "tasks.csv", SUMMARY_FIELDS, summary)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"{len(rows)} lượt tìm. Đã thấy ảnh đúng trong "
          f"{sum(group['outcome'] == 'hit' for group in summary)}/"
          f"{sum(group['outcome'] in ('hit', 'miss') for group in summary)} nhóm đối chiếu được. "
          f"{sum(group['outcome'] in ('unmapped', 'error') for group in summary)} nhóm thiếu ánh xạ hoặc lỗi.")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
