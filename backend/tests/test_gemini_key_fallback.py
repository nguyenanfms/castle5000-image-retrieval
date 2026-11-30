import json
import time

import httpx
import pytest

from app.config import Settings
from app.qa_client import GeminiQAClient
from app.qa_evidence import EvidenceInput
from app.search_plan import SearchPlanner


@pytest.mark.parametrize("status", [400, 401, 403])
async def test_gemini_retries_same_image_batch_with_another_key(status):
    seen = []

    def handler(request):
        api_key = request.url.params["key"]
        seen.append((api_key, request.content))
        if api_key == "bad":
            return httpx.Response(status, json={"error": {"details": [{"reason": "API_KEY_INVALID"}]}})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "{}"}]}}]})

    client = GeminiQAClient("bad", "model", backup_api_key="good", transport=httpx.MockTransport(handler))
    image = EvidenceInput(evidence_id="e1", image_id="frame.jpg", image_bytes=b"image")
    try:
        for _ in range(2):
            assert await client.structured("Observe", [image], time.monotonic() + 10) == {}
        assert [key for key, _ in seen] == ["bad", "good", "good"]
        assert seen[0][1] == seen[1][1]
    finally:
        await client.aclose()


async def test_search_planner_uses_qa_keys_after_auth_error_and_caches_by_query():
    keys = []
    plan = {"global_query_en": "kitchen", "detail_queries_en": [], "conditions": []}

    def handler(request):
        keys.append(request.headers["x-goog-api-key"])
        if keys[-1] != "working-qa-key":
            return httpx.Response(401)
        return httpx.Response(200, json={"candidates": [
            {"content": {"parts": [{"text": json.dumps(plan)}]}}
        ]})

    settings = Settings(_env_file=None, search_plan_api_key="planner-key",
                        search_plan_api_key_backup="planner-backup", qa_provider="gemini",
                        qa_api_key="working-qa-key")
    planner = SearchPlanner(settings, transport=httpx.MockTransport(handler))
    try:
        assert (await planner.plan("kitchen", "en")).global_query_en == "kitchen"
        await planner.plan("kitchen", "en")
        assert not planner.pending and len(planner.cache) == 1
        assert keys == ["planner-key", "planner-backup", "working-qa-key"]
    finally:
        await planner.aclose()


async def test_kis_reuses_plan_after_restart(tmp_path):
    from app.query_plan_cache import QueryPlanCache

    path = tmp_path / "plans.sqlite3"
    plan = {"global_query_en": "a kitchen", "detail_queries_en": ["kitchen"], "conditions": []}
    settings = Settings(_env_file=None, search_plan_api_key="key")
    client = SearchPlanner(settings, plan_store=QueryPlanCache(path), transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"candidates": [
            {"content": {"parts": [{"text": json.dumps(plan)}]}}
        ]})))
    try:
        first = await client.plan("a kitchen", "en")
    finally:
        await client.aclose()
    restarted = SearchPlanner(settings, plan_store=QueryPlanCache(path), transport=httpx.MockTransport(
        lambda request: pytest.fail("A remembered query should not call Gemini again.")))
    try:
        assert await restarted.plan(" a  kitchen ", "en") == first
    finally:
        await restarted.aclose()
