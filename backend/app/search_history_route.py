"""Record the HTTP contract without instrumenting ranking or model code."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from urllib.parse import unquote

from fastapi.concurrency import run_in_threadpool
from fastapi.routing import APIRoute
from starlette.requests import Request
from starlette.responses import Response

from .search_history import append_event, history_path

logger = logging.getLogger(__name__)


def _image_ranking(rows: list) -> list[dict]:
    ranking = []
    for rank, row in enumerate(rows, start=1):
        image_id = (row.get("id") or row.get("image_id") or row.get("filename")) if isinstance(row, dict) else row
        if isinstance(image_id, str) and image_id:
            item = {"rank": rank, "image_id": image_id}
            if isinstance(row, dict) and row.get("key"):
                item["key"] = row["key"]
                if row.get("item_name") and not row.get("ambiguous_item"):
                    item["item_name"] = row["item_name"]
            if isinstance(row, dict) and isinstance(row.get("score"), (int, float)):
                item["score"] = row["score"]
            ranking.append(item)
    return ranking


def _event(endpoint: str, request: Request, payload: dict, result: dict) -> dict:
    if endpoint in {"/api/search", "/api/dres/auto/prepare"}:
        query = result.get("query", payload.get("query", "")).strip()
        original_header = request.headers.get("x-search-original-query", "")
        original = unquote(original_header).strip()
        rows = result.get("results")
        event = {
            "query": query,
            "original_query": payload.get("hint") or original or query,
            "detail_queries": result.get("detail_queries", payload.get("detail_queries", [])),
            "conditions": payload.get("conditions", []),
            "requested_k": payload.get("k"),
            "requested_mode": payload.get("mode"),
            "mode": result.get("mode") or result.get("search_mode"),
            "index_version": result.get("index_version"),
            "took_ms": result.get("took_ms"),
            "ranking": _image_ranking(rows) if isinstance(rows, list) else None,
        }
        for field in ("batch", "hour", "image_key"):
            if field in payload:
                event[field] = payload[field]
        if endpoint == "/api/dres/auto/prepare":
            preview = result.get("preview") or {}
            evidence = preview.get("evidence") or {}
            event.update(kind=result.get("kind"), answer=preview.get("answer"),
                         status="prepared" if preview else "no_selection",
                         evidence_ids=[evidence["filename"]] if evidence.get("filename") else [])
        return event

    scope = result.get("examined_scope") or {}
    rows = scope.get("retrieved_image_ids")
    return {
        "query": payload.get("question", "").strip(),
        "retrieval_query": payload.get("retrieval_query"),
        "mode": payload.get("mode"),
        "selected_image_id": payload.get("image_id"),
        "request_id": result.get("request_id"),
        "took_ms": result.get("took_ms"),
        "status": result.get("status"),
        "answer": result.get("answer"),
        "short_answer": result.get("short_answer"),
        "sub_query_count": len(result.get("sub_query_analyses") or []),
        "examined_count": result.get("examined_count"),
        "searched_count": result.get("searched_count"),
        "ranking": _image_ranking(rows) if isinstance(rows, list) else None,
        "evidence_ids": [item["image_id"] for item in _image_ranking(result.get("evidence", []))],
    }


class SearchHistoryRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()
        if self.path not in {"/api/search", "/api/qa", "/api/dres/auto/prepare"} or "POST" not in (self.methods or ()):
            return handler

        async def record(request: Request) -> Response:
            started_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            response = await handler(request)
            if not 200 <= response.status_code < 300:
                return response
            try:
                event = _event(self.path, request, await request.json(), json.loads(response.body))
                event["source"] = getattr(request.app.state, "search_history_source", "retrieval")
                event["owner"] = getattr(request.state, "history_owner", None)
                await run_in_threadpool(append_event, history_path(), started_at, self.path, event)
            except Exception as exc:
                logger.warning("Search history write failed for %s (%s)", self.path, type(exc).__name__)
            return response

        return record
