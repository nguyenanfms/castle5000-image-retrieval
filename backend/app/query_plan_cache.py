"""Store the first validated interpretation for a query and model version."""

import asyncio
import hashlib
import json
import logging
import sqlite3
from collections import OrderedDict
from contextlib import closing
from unicodedata import normalize

from pydantic import ValidationError

log = logging.getLogger(__name__)


def normalize_query(text):
    return " ".join(normalize("NFC", text).split())


def plan_key(*parts):
    payload = json.dumps(parts, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


class QueryPlanCache:
    def __init__(self, path=None, capacity=2048):
        self.path = path
        self.capacity = capacity
        self.entries = OrderedDict()

    async def get(self, key, schema):
        raw = self.entries.get(key)
        if raw is None and self.path is not None and self.path.exists():
            try:
                raw = await asyncio.to_thread(self._read, key)
            except (OSError, sqlite3.Error) as exc:
                log.warning("query_plan_cache_read_failed type=%s", type(exc).__name__)
        if raw is None:
            return None
        try:
            plan = schema.model_validate_json(raw)
        except ValidationError:
            return None
        self._keep(key, raw)
        return plan

    async def remember(self, key, plan):
        raw = plan.model_dump_json()
        if self.path is not None:
            try:
                raw = await asyncio.to_thread(self._write, key, raw)
            except (OSError, sqlite3.Error) as exc:
                log.warning("query_plan_cache_write_failed type=%s", type(exc).__name__)
        raw = self.entries.get(key, raw)
        try:
            result = type(plan).model_validate_json(raw)
        except ValidationError:
            return plan
        self._keep(key, raw)
        return result

    def _keep(self, key, raw):
        self.entries[key] = raw
        self.entries.move_to_end(key)
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)

    def _read(self, key):
        with closing(sqlite3.connect(self.path, timeout=1)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='query_plans'").fetchone():
                return None
            row = db.execute("SELECT plan FROM query_plans WHERE cache_key=?", (key,)).fetchone()
            return row[0] if row else None

    def _write(self, key, raw):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=1)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS query_plans (
                id INTEGER PRIMARY KEY, cache_key TEXT UNIQUE NOT NULL, plan TEXT NOT NULL
            )""")
            inserted = db.execute("INSERT OR IGNORE INTO query_plans(cache_key, plan) VALUES (?, ?)", (key, raw))
            if inserted.rowcount:
                db.execute("""DELETE FROM query_plans WHERE id <= (
                    SELECT id FROM query_plans ORDER BY id DESC LIMIT 1 OFFSET ?
                )""", (self.capacity,))
            return db.execute("SELECT plan FROM query_plans WHERE cache_key=?", (key,)).fetchone()[0]
