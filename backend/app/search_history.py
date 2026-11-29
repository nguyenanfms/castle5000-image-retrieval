"""Local, append-only records of ranked results returned by the search API."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parents[2] / "output" / "search-history.sqlite3"


def history_path() -> Path:
    return Path(os.environ.get("SEARCH_HISTORY_DB") or DEFAULT_DB)


def append_event(path: Path, timestamp: str, endpoint: str, event: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=1.0)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS search_events (
                id INTEGER PRIMARY KEY,
                timestamp TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                event_json TEXT NOT NULL
            )
        """)
        db.execute(
            "INSERT INTO search_events (timestamp, endpoint, event_json) VALUES (?, ?, ?)",
            (timestamp, endpoint, json.dumps(event, ensure_ascii=False)),
        )


def read_events(path: Path) -> dict[int, dict]:
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        return {
            event_id: {"history_id": event_id, "timestamp": timestamp, "endpoint": endpoint,
                       **json.loads(event)}
            for event_id, timestamp, endpoint, event in db.execute(
                "SELECT id, timestamp, endpoint, event_json FROM search_events ORDER BY id"
            )
        }


def history_page(path: Path, owner: str, before: int | None) -> dict:
    if not path.exists():
        return {"events": [], "next": None}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            """SELECT id, timestamp, endpoint, event_json FROM search_events
               WHERE json_extract(event_json, '$.owner') = ? AND (? IS NULL OR id < ?)
               ORDER BY id DESC LIMIT 21""", (owner, before, before)
        ).fetchall()
    events = []
    for ident, timestamp, endpoint, raw in rows[:20]:
        event = json.loads(raw)
        event.pop("owner", None)
        events.append(dict(event, history_id=ident, timestamp=timestamp, endpoint=endpoint))
    return {"events": events, "next": events[-1]["history_id"] if len(rows) > 20 else None}
