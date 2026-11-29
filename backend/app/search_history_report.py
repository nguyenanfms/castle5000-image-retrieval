"""Export search history and compare teacher-provided image IDs offline."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

from .search_history import history_path, read_events

FIELDS = (
    "history_id", "timestamp", "endpoint", "original_query", "query", "retrieval_query",
    "mode", "requested_k", "index_version", "took_ms", "result_count", "qa_status",
    "answer", "short_answer", "source", "kind", "batch", "hour", "image_key",
)
TOP_K = (1, 5, 10, 50)


def _summary(event: dict) -> dict:
    row = {field: event.get(field) for field in FIELDS}
    row["qa_status"] = event.get("status")
    row["source"] = event.get("source", "retrieval")
    ranking = event.get("ranking")
    row["result_count"] = len(ranking) if ranking is not None else None
    return row


def list_rows(events: dict[int, dict]):
    for event in events.values():
        ranking = event.get("ranking")
        yield {
            **_summary(event),
            "image_ids": json.dumps([item["image_id"] for item in ranking], ensure_ascii=False)
            if ranking is not None else None,
            "evidence_ids": json.dumps(event["evidence_ids"], ensure_ascii=False)
            if "evidence_ids" in event else None,
        }


def _image_key(image_id: str) -> str:
    image_id = image_id.strip()
    for suffix in (".jpg", ".jpeg"):
        if image_id.lower().endswith(suffix):
            return image_id[:-len(suffix)]
    return image_id


def evaluate_rows(events: dict[int, dict], answers: Path):
    with answers.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"history_id", "image_id"}.issubset(reader.fieldnames or []):
            raise ValueError("The answers CSV must have history_id and image_id columns.")
        for row in reader:
            raw_id = (row["history_id"] or "").strip()
            image_id = (row["image_id"] or "").strip()
            image_key = _image_key(image_id)
            if not raw_id.isascii() or not raw_id.isdigit() or not image_key:
                raise ValueError(f"Invalid history_id or image_id at CSV line {reader.line_num}.")
            event = events.get(int(raw_id))
            if event is None:
                raise ValueError(f"Unknown history_id {raw_id} at CSV line {reader.line_num}.")

            ranking = event.get("ranking")
            rank = None
            for item in ranking or []:
                filename = _image_key(item["image_id"])
                dres_id = item.get("item_name")
                if event.get("source", "retrieval") == "retrieval":
                    dres_id = "day1_Kitchen_" + filename
                if image_key in (filename, dres_id, item.get("key")):
                    rank = item["rank"]
                    break
            status = "no_ranking" if ranking is None else "found" if rank is not None else "not_found"
            yield {
                **_summary(event), "expected_image_id": image_id, "rank": rank, "match_status": status,
                **{f"hit_at_{k}": int(rank is not None and rank <= k) if ranking is not None else None
                   for k in TOP_K},
            }


def _spreadsheet_cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=history_path(), help="Path to the history database.")
    parser.add_argument("--output", type=Path, help="Report CSV path. Defaults to stdout.")
    parser.add_argument("--answers", type=Path, help="Ground-truth CSV with history_id,image_id columns.")
    args = parser.parse_args(argv)
    try:
        events = read_events(args.db)
        if args.answers is None:
            fields = (*FIELDS, "image_ids", "evidence_ids")
            rows = list(list_rows(events))
        else:
            fields = (*FIELDS, "expected_image_id", "rank", "match_status", *(f"hit_at_{k}" for k in TOP_K))
            rows = list(evaluate_rows(events, args.answers))
        if args.output is None:
            _write_csv(sys.stdout, fields, rows)
        else:
            inputs = [args.db, args.answers]
            if any(path and path.resolve() == args.output.resolve() for path in inputs):
                raise ValueError("The report path must differ from the database and answers paths.")
            with args.output.open("w", encoding="utf-8-sig", newline="") as output:
                _write_csv(output, fields, rows)
    except (OSError, sqlite3.Error, ValueError, csv.Error) as exc:
        parser.exit(1, f"Search history: {exc}\n")


def _write_csv(output, fields, rows) -> None:
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows({key: _spreadsheet_cell(value) for key, value in row.items()} for row in rows)


if __name__ == "__main__":
    main()
