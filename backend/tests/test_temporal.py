import numpy as np

from app.schemas import TemporalQuery
from app.temporal import Timeline


def test_context_direction_crosses_hour_without_using_target():
    timeline = Timeline(["18_3598.jpg", "19_5.jpg", "19_25.jpg"])
    strength = np.array([0.9, 1.0, 0.2])
    assert timeline.context_scores(strength, "before")[1] > 0.8
    assert timeline.context_scores(strength, "after")[1] < 0.2
    assert timeline.context_scores(strength, "after")[-1] == 0


def test_last_frame_is_preferred_within_each_separate_run():
    timeline = Timeline([f"19_{second}.jpg" for second in (1, 8, 15, 22, 29, 36)])
    strength = np.array([0.8, 0.8, 0, 0.8, 0.8, 0])
    scores = timeline.boundary_scores(strength, "last")
    assert scores[1] == scores[4] == 0.8
    assert scores[0] < scores[1]
    assert scores[3] < scores[4]
    assert scores[2] == scores[5] == 0


def test_alternative_time_windows_are_soft_and_missing_time_has_no_bonus():
    timeline = Timeline(["08_100.jpg", "13_100.jpg", "20_100.jpg", "unknown.jpg"])
    query = TemporalQuery(time_windows=[
        {"start_minute": 300, "end_minute": 539, "sigma_minutes": 60, "weight": 0.7},
        {"start_minute": 1200, "end_minute": 1439, "sigma_minutes": 60, "weight": 0.7},
    ])
    early, afternoon, late, unknown = timeline.score(query, {})
    assert early == late > afternoon > unknown == 0


def test_temporal_planner_parses_action_relative_to_the_target_frame():
    import asyncio
    import json

    import httpx

    from app.config import Settings
    from app.search_plan import SearchPlanner

    context = {"direction": "after", "description_en": "A man cuts the pineapple."}
    expected = {"global_query_en": "A man holds up a pineapple.", "detail_queries_en": [],
                "conditions": [], "temporal": {"context": [context]}}

    def generate(request):
        schema = json.loads(request.content)["generationConfig"]["responseSchema"]
        assert "temporal" in schema["properties"]
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(expected)}]}}]})

    async def exercise():
        planner = SearchPlanner(Settings(_env_file=None, search_plan_api_key="test"),
                                transport=httpx.MockTransport(generate))
        try:
            actual = await planner.plan("Tìm ảnh người đàn ông giơ dứa, sau đó cắt dứa.", "auto")
            assert actual.global_query_en == expected["global_query_en"]
            assert actual.temporal.context[0].model_dump() == context
        finally:
            await planner.aclose()

    asyncio.run(exercise())


def test_temporal_planner_keeps_legacy_plan_for_query_without_time():
    import asyncio
    import json

    import httpx

    from app.config import Settings
    from app.search_plan import SearchPlanner

    requests = []

    def generate(request):
        schema = json.loads(request.content)["generationConfig"]["responseSchema"]
        requests.append("temporal" in schema["properties"])
        plan = {"global_query_en": "Different caption" if requests[-1] else "Original caption",
                "detail_queries_en": [], "conditions": []}
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}]})

    async def exercise():
        planner = SearchPlanner(Settings(search_plan_api_key="test", search_temporal_enabled=True),
                                transport=httpx.MockTransport(generate))
        try:
            actual = await planner.plan("Một người mở tủ lạnh.", "auto")
            assert actual.global_query_en == "Original caption"
            assert actual.temporal is None
        finally:
            await planner.aclose()

    asyncio.run(exercise())
    assert requests == [True, False]


def test_temporal_plan_is_forwarded_to_shared_search():
    import asyncio
    from types import SimpleNamespace

    from app.qa_kis import KisFinder

    temporal = TemporalQuery(context=[{"direction": "after", "description_en": "The man cuts the pineapple."}])

    class Planner:
        async def plan(self, query, language):
            return SimpleNamespace(global_query_en="A man holds up a pineapple.", detail_queries_en=[],
                                   conditions=[], temporal=temporal)

    class Engine:
        async def search_demo(self, *args, **kwargs):
            self.temporal = kwargs["temporal"]
            return [], 0, "clip_region", None, None

    engine = Engine()
    asyncio.run(KisFinder(Planner(), engine, None).find("Giơ dứa rồi cắt"))
    assert engine.temporal == temporal


def test_verifier_cannot_check_or_label_images_beyond_top_n():
    import asyncio
    from types import SimpleNamespace

    from app.search_verify import SearchVerifier

    ids = [f"14_{i * 60}.jpg" for i in range(12)]
    engine = SimpleNamespace(has_id=lambda image_id: image_id in ids)
    verifier = SearchVerifier(SimpleNamespace(), None, engine)
    checked = []

    async def reverse_candidates(query, details, candidates, keep):
        assert candidates == ids[:10] and keep == 10
        return candidates[::-1], candidates[::-1]

    async def reject_batch(query, requirements, batch, language, deadline):
        checked.extend(batch)
        return {image_id: {"match": "no"} for image_id in batch}

    verifier.metadata_order = reverse_candidates
    verifier._verify_batch = reject_batch
    result = asyncio.run(verifier.verify("washing dishes", [], [], ids, limit=10))
    assert set(checked) == set(ids[:10])
    assert set(result["verdicts"]) == set(ids[:10])
