"""Local, append-only records of ranked results returned by the search API."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parents[2] / "output" / "search-history.sqlite3"


def history_path() -> Path:
    return Path(os.environ.get("SEARCH_HISTORY_DB") or DEFAULT_DB)


def keep_days() -> int:
    """SEARCH_HISTORY_KEEP_DAYS: how many days of history to keep; 0 or unset keeps everything."""
    try:
        return max(0, int(os.environ.get("SEARCH_HISTORY_KEEP_DAYS") or 0))
    except ValueError:
        return 0


def prune_history(path: Path, days: int, now: datetime | None = None) -> int:
    """Delete events older than `days` days and shrink the file. Events graded with relevance labels stay:
    they feed the MRR / Hit@K figures in the history dialog."""
    if days <= 0 or not path.exists():
        return 0
    cutoff = ((now or datetime.now(timezone.utc)) - timedelta(days=days)).isoformat(timespec="milliseconds")
    with closing(sqlite3.connect(path, timeout=5.0)) as db:
        with db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='search_events'").fetchone():
                return 0
            graded = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='relevance'").fetchone()
            keep = " AND id NOT IN (SELECT event_id FROM relevance)" if graded else ""
            removed = db.execute(f"DELETE FROM search_events WHERE timestamp < ?{keep}", (cutoff,)).rowcount
        if removed:
            db.execute("VACUUM")
    return removed


_pruned_on = None


def append_event(path: Path, timestamp: str, endpoint: str, event: dict) -> None:
    global _pruned_on
    if _pruned_on != timestamp[:10]:  # once a day: the first event of each day prunes old ones
        _pruned_on = timestamp[:10]
        prune_history(path, keep_days())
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


def history_page(path: Path, owner: str, before: int | None, kind: str | None = None) -> dict:
    if not path.exists():
        return {"events": [], "summary": None, "counts": {"total": 0, "kis": 0, "qa": 0}, "next": None}
    kind_filter = ""
    params: list = [owner, before, before]
    if kind == "qa":
        kind_filter = " AND endpoint = '/api/qa'"
    elif kind == "kis":
        kind_filter = " AND endpoint != '/api/qa'"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        counts_row = db.execute(
            """SELECT
                 COUNT(*),
                 SUM(CASE WHEN endpoint != '/api/qa' THEN 1 ELSE 0 END),
                 SUM(CASE WHEN endpoint = '/api/qa' THEN 1 ELSE 0 END)
               FROM search_events
               WHERE json_extract(event_json, '$.owner') = ?""",
            (owner,),
        ).fetchone()
        total_n = int(counts_row[0] or 0)
        kis_n = int(counts_row[1] or 0)
        qa_n = int(counts_row[2] or 0)
        rows = db.execute(
            f"""SELECT id, timestamp, endpoint, event_json FROM search_events
                WHERE json_extract(event_json, '$.owner') = ? AND (? IS NULL OR id < ?){kind_filter}
                ORDER BY id DESC LIMIT 21""", params
        ).fetchall()
        labels = {}
        summary = None
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='relevance'").fetchone():
            labels = dict(db.execute("""
                SELECT r.event_id,r.labels FROM relevance r JOIN search_events e ON e.id=r.event_id
                WHERE json_extract(e.event_json,'$.owner')=? AND (? IS NULL OR e.id < ?)
                ORDER BY e.id DESC LIMIT 21""", (owner, before, before)))
            summary = _aggregate(db, owner)
    events = []
    for ident, timestamp, endpoint, raw in rows[:20]:
        event = json.loads(raw)
        event.pop("owner", None)
        event["expected_ids"] = json.loads(labels.get(ident, "[]"))
        event["metrics"] = _metrics(event.get("ranking") or [], event["expected_ids"])
        events.append(dict(event, history_id=ident, timestamp=timestamp, endpoint=endpoint))
    return {"events": events, "summary": summary, "counts": {"total": total_n, "kis": kis_n, "qa": qa_n},
            "next": events[-1]["history_id"] if len(rows) > 20 else None}


def _metrics(ranking, labels):
    def key(name):
        return name.strip().removeprefix("day1_Kitchen_").removesuffix(".jpg").removesuffix(".jpeg")
    relevant = {key(name) for name in labels}
    if not relevant:
        return None
    ranks = [item["rank"] for item in ranking if key(item["image_id"]) in relevant]
    first = min(ranks, default=None)
    return {"rank": first, "rr": 1 / first if first else 0,
            **{f"hit{k}": int(bool(first and first <= k)) for k in (1, 5, 10)}}


def _aggregate(db, owner):
    row = db.execute("""
        SELECT count(*), avg(rr), avg(hit1), avg(hit5), avg(hit10)
        FROM relevance WHERE owner=?""", (owner,)).fetchone()
    return dict(zip(("count","mrr","hit1","hit5","hit10"), row))


def save_relevance(path, owner, history_id, labels):
    if not path.exists():
        return None
    with closing(sqlite3.connect(path)) as db, db:
        row = db.execute("""SELECT event_json FROM search_events WHERE id=?
                            AND json_extract(event_json,'$.owner')=?""", (history_id, owner)).fetchone()
        if not row or json.loads(row[0]).get("ranking") is None:
            return None
        db.execute("""CREATE TABLE IF NOT EXISTS relevance (
            event_id INTEGER PRIMARY KEY, owner TEXT NOT NULL, labels TEXT NOT NULL,
            rr REAL NOT NULL, hit1 INTEGER NOT NULL, hit5 INTEGER NOT NULL, hit10 INTEGER NOT NULL)""")
        labels = list(dict.fromkeys(label.strip() for label in labels))
        metrics = _metrics(json.loads(row[0])["ranking"], labels)
        if metrics:
            db.execute("INSERT OR REPLACE INTO relevance VALUES (?,?,?,?,?,?,?)",
                       (history_id, owner, json.dumps(labels), metrics["rr"], metrics["hit1"],
                        metrics["hit5"], metrics["hit10"]))
        else:
            db.execute("DELETE FROM relevance WHERE event_id=?", (history_id,))
        return {"metrics": metrics, "summary": _aggregate(db, owner)}
