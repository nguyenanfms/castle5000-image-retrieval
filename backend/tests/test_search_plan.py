import asyncio
import json

import httpx
import pytest

from app.config import Settings
from app.schemas import SearchPlan
from app.search_plan import SearchPlanError, SearchPlanner, compact_region_details


def test_compacts_stripe_phrases_without_changing_the_caption_or_colors():
    caption = "A man wears a sweater with horizontal stripes and a light top and black bottom."
    plan = SearchPlan(global_query_en=caption, detail_queries_en=[
        "man in a light and black horizontally striped sweater", "man in a sweater with horizontal stripes",
    ])
    actual = compact_region_details(plan)
    assert actual.global_query_en == caption
    assert actual.detail_queries_en == ["man in a light and black striped sweater", "man in a striped sweater"]


def test_keeps_stripe_directions_when_the_query_distinguishes_them():
    plan = SearchPlan(global_query_en="One shirt has horizontal stripes. The other has vertical stripes.",
                      detail_queries_en=["horizontally striped shirt", "vertically striped shirt"])
    assert compact_region_details(plan) == plan


def test_search_planner_sends_only_text_once_and_reuses_plan():
    requests = []
    plan = {"global_query_en": "a faucet beside a kitchen island", "detail_queries_en": ["faucet", "kitchen island"],
            "conditions": [{"kind": "near", "subject": "faucet", "target": "kitchen island"}]}

    async def generate(request):
        assert request.headers["x-goog-api-key"] == "test"
        requests.append(json.loads(request.content))
        await asyncio.sleep(0)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}]})

    async def exercise():
        planner = SearchPlanner(Settings(search_plan_api_key="test"), transport=httpx.MockTransport(generate))
        try:
            first, second = await asyncio.gather(
                planner.plan("vòi rửa chén cạnh bàn đảo bếp", "vi"),
                planner.plan("vòi rửa chén cạnh bàn đảo bếp", "auto"),
            )
            assert first == second == await planner.plan("vòi rửa chén cạnh bàn đảo bếp", "vi")
            assert first.model_dump(exclude_none=True) == plan
        finally:
            await planner.aclose()

    asyncio.run(exercise())
    assert len(requests) == 1
    for part in requests[0]["contents"][0]["parts"]:
        assert set(part) == {"text"}


@pytest.mark.parametrize(("query", "caption", "subject"), [
    ("Không có ai trong ảnh", "No people are visible.", "person"),
    ("No one in the picture.", "No people are visible.", "person"),
    ("Không có chai trong ảnh", "No bottles are visible.", "bottle"),
])
def test_exclusions_use_the_same_planner_without_adding_a_setting(query, caption, subject):
    calls = []
    expected = {"global_query_en": caption, "detail_queries_en": [],
                "conditions": [{"kind": "absent", "subject": subject}]}

    def generate(request):
        payload = json.loads(request.content)
        calls.append(json.loads(payload["contents"][0]["parts"][0]["text"]))
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(expected)}]}}]})

    async def exercise():
        planner = SearchPlanner(Settings(search_plan_api_key="test"), transport=httpx.MockTransport(generate))
        try:
            plan = await planner.plan(query, "auto")
            assert plan.model_dump(exclude_none=True) == expected
        finally:
            await planner.aclose()

    asyncio.run(exercise())
    assert calls == [{"query": query, "language": "auto"}]


@pytest.mark.parametrize("reply", [httpx.Response(429), httpx.Response(200, json={"candidates": []})])
def test_search_planner_failure_returns_manual_fallback_without_retry(reply):
    count = 0

    def generate(request):
        nonlocal count
        count += 1
        return reply

    async def exercise():
        planner = SearchPlanner(Settings(search_plan_api_key="test"), transport=httpx.MockTransport(generate))
        try:
            with pytest.raises(SearchPlanError, match="nhập mô tả tiếng Anh"):
                await planner.plan("vòi rửa chén", "auto")
        finally:
            await planner.aclose()

    asyncio.run(exercise())
    assert count == 1


def test_search_planner_supports_ollama_openai_compatible():
    from types import SimpleNamespace
    def handler(request):
        assert request.url.path.endswith("/chat/completions")
        body = json.loads(request.content)
        assert body["model"] == "qwen2.5vl:7b"
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps({
                "global_query_en": "a man opens a fridge",
                "detail_queries_en": ["man in blue shirt"],
                "conditions": [],
            })}}]
        })

    planner = SearchPlanner(
        SimpleNamespace(
            search_plan_api_key="", search_plan_model="gemini-3.5-flash-lite",
            search_plan_timeout_s=10.0, search_plan_cache_size=8,
            qa_provider="gemini", qa_api_key="", qa_base_url="",
            qa_ollama_base_url="http://127.0.0.1:11434/v1", qa_ollama_model="qwen2.5vl:7b",
        ),
        transport=httpx.MockTransport(handler),
        provider="ollama",
    )
    plan = asyncio.run(planner.plan("người đàn ông mở tủ lạnh", "vi"))
    assert plan.global_query_en == "a man opens a fridge"
    asyncio.run(planner.aclose())


def test_corpus_vocabulary_lists_the_metadata_words_without_colours(tmp_path):
    import json
    from app.search_plan import corpus_vocabulary
    rows = [{"image_id": f"{i}.jpg", "metadata": {"people": [
        {"upper_clothing": "blue athletic shirt", "headwear": "head-mounted camera", "holding": ["red cutting board"]},
        {"upper_clothing": "cream, black, and brown horizontal striped sweater", "headwear": ""}],
        "objects": [{"name": "kitchen island"}]}} for i in range(3)]
    (tmp_path / "metadata.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    text = corpus_vocabulary(tmp_path)
    assert "garments: athletic shirt, horizontal striped sweater" in text
    assert "headwear: head-mounted camera" in text and "held: cutting board" in text and "objects: kitchen island" in text
    assert "blue" not in text.split("\n", 2)[2] and corpus_vocabulary(tmp_path / "missing") == ""
