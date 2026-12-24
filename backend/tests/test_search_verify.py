from types import SimpleNamespace

import numpy as np

from app.qa_client import QAUnavailableError
from app.schemas import SearchCondition
from app.search_verify import SearchVerifier, parse_verdicts, pick_diverse, requirements_for


def engine_with(vectors):
    ids = [f"{i}.jpg" for i in range(len(vectors))]
    return SimpleNamespace(_global_vectors=np.asarray(vectors, dtype=np.float32),
                           vector_index=SimpleNamespace(ids=ids), has_id=lambda x: x in ids)


def test_requirements_list_phrases_then_conditions():
    reqs = requirements_for(["red mug"], [SearchCondition(kind="absent", subject="person"),
                                         SearchCondition(kind="at_least", subject="person", count=2)])
    assert [r["text"] for r in reqs] == ["Visible: red mug", "There is no person visible.",
                                         "At least 2 person visible."]
    assert [r["id"] for r in reqs] == [1, 2, 3]
    whole = requirements_for(["red mug"], [], "A red mug on the table")
    assert whole[0]["text"] == "Whole description fits this image: A red mug on the table"


def test_pick_diverse_skips_near_duplicates():
    engine = engine_with([[1, 0], [0.999, 0.0447], [0, 1], [0.7071, 0.7071]])
    chosen, skipped = pick_diverse(["0.jpg", "1.jpg", "2.jpg", "3.jpg"], engine, limit=3)
    assert chosen == ["0.jpg", "2.jpg", "3.jpg"] and skipped == 1


def test_parse_verdicts_rejects_unknown_ids_and_fixes_inconsistent_match():
    raw = {"images": [
        {"image_id": "a.jpg", "match": "yes", "reason": "ok",
         "requirements": [{"id": 1, "status": "met"}, {"id": 2, "status": "violated", "note": "a person"}],
         "boxes": [{"label": "mug", "box_2d": [100, 200, 400, 300]}, {"label": "bad", "box_2d": [500, 500, 200, 900]}]},
        {"image_id": "z.jpg", "match": "yes", "requirements": []},
        {"image_id": "b.jpg", "match": "maybe", "requirements": [{"id": 9, "status": "met"}]},
    ]}
    out = parse_verdicts(raw, {"a.jpg", "b.jpg"}, {1, 2})
    assert set(out) == {"a.jpg", "b.jpg"}
    assert out["a.jpg"]["match"] == "partial"  # a violated requirement is never a full match
    # box_2d [ymin, xmin, ymax, xmax] on 0-1000 becomes [x1, y1, x2, y2] in 0..1
    assert out["a.jpg"]["boxes"] == [{"label": "mug", "box": [0.2, 0.1, 0.3, 0.4]}]
    assert out["b.jpg"]["match"] == "partial"
    assert [c["status"] for c in out["b.jpg"]["requirements"]] == ["unclear", "unclear"]


async def test_verify_keeps_good_batches_when_one_batch_fails():
    engine = engine_with(np.eye(8))
    calls = []

    class Client:
        def is_ready(self):
            return True

        async def structured(self, prompt, evidence, deadline):
            ids = [e.image_id for e in evidence]
            calls.append(ids)
            if "4.jpg" in ids:
                raise QAUnavailableError("Gemini quá tải")
            return {"images": [{"image_id": i, "match": "yes", "reason": "",
                                "requirements": [{"id": 1, "status": "met"}]} for i in ids]}

    loader = SimpleNamespace(load_for_image=lambda image_id, *a: SimpleNamespace(
        items=[SimpleNamespace(image_id=image_id)]))
    verifier = SearchVerifier(SimpleNamespace(search_verify_timeout_s=10),
                              SimpleNamespace(client=Client(), evidence_loader=loader), engine)
    result = await verifier.verify("a mug", ["mug"], [], [f"{i}.jpg" for i in range(8)])
    assert sorted(calls) == [["0.jpg", "1.jpg", "2.jpg", "3.jpg"], ["4.jpg", "5.jpg", "6.jpg", "7.jpg"]]
    assert result["checked_ids"] == ["0.jpg", "1.jpg", "2.jpg", "3.jpg"]
    assert result["errors"] and not result["cache_hit"]


async def test_malformed_batch_is_retried_in_halves():
    from app.qa_client import QAInvalidOutputError
    engine = engine_with(np.eye(4))
    calls = []

    class Client:
        def is_ready(self):
            return True

        async def structured(self, prompt, evidence, deadline):
            ids = [e.image_id for e in evidence]
            calls.append(ids)
            if len(ids) == 4:
                raise QAInvalidOutputError()
            return {"images": [{"image_id": i, "match": "no", "requirements": []} for i in ids]}

    loader = SimpleNamespace(load_for_image=lambda image_id, *a: SimpleNamespace(
        items=[SimpleNamespace(image_id=image_id)]))
    verifier = SearchVerifier(SimpleNamespace(search_verify_timeout_s=10),
                              SimpleNamespace(client=Client(), evidence_loader=loader), engine)
    result = await verifier.verify("x", ["mug"], [], [f"{i}.jpg" for i in range(4)])
    assert calls == [["0.jpg", "1.jpg", "2.jpg", "3.jpg"], ["0.jpg", "1.jpg"], ["2.jpg", "3.jpg"]]
    assert sorted(result["checked_ids"]) == ["0.jpg", "1.jpg", "2.jpg", "3.jpg"] and not result["errors"]


def test_unconfirmed_whole_description_is_not_a_full_match():
    raw = {"images": [{"image_id": "a.jpg", "match": "yes",
                       "requirements": [{"id": 1, "status": "unclear"}, {"id": 2, "status": "met"}]}]}
    assert parse_verdicts(raw, {"a.jpg"}, {1, 2}, whole_id=1)["a.jpg"]["match"] == "partial"


def test_person_attributes_are_bound_to_the_one_person():
    from app.schemas import SearchPlan
    from app.search_plan import bind_person_attributes
    plan = SearchPlan(global_query_en="A woman stands at the stove.", conditions=[],
                      detail_queries_en=["woman with long black hair", "long-sleeved white shirt", "dark shorts",
                                         "black stove"])
    assert bind_person_attributes(plan).detail_queries_en == [
        "woman with long black hair in long-sleeved white shirt and dark shorts", "black stove"]
    two = plan.model_copy(update={"detail_queries_en": ["woman", "man", "red shirt"]})
    assert bind_person_attributes(two).detail_queries_en == ["woman", "man", "red shirt"]


def test_zoom_rejects_a_match_the_close_up_contradicts():
    from app.search_verify import apply_zoom, key_requirement
    reqs = requirements_for(["kitchen counter", "woman in a white shirt"], [], "A woman in white")
    key = key_requirement(reqs)
    assert key["text"] == "Visible: woman in a white shirt"
    verdict = {"match": "yes", "reason": "", "boxes": [],
               "requirements": [{"id": r["id"], "status": "met", "note": ""} for r in reqs]}
    rejected = apply_zoom(verdict, key["id"], {"status": "violated", "note": "áo màu tối"})
    assert rejected["match"] == "no"
    assert next(c for c in rejected["requirements"] if c["id"] == key["id"])["status"] == "violated"
    assert apply_zoom(verdict, key["id"], {"status": "unclear", "note": ""})["match"] == "partial"
    assert apply_zoom(verdict, key["id"], {"status": "met", "note": ""})["match"] == "yes"


async def test_full_match_without_a_located_subject_is_downgraded():
    engine = engine_with(np.eye(2))

    class Client:
        def is_ready(self):
            return True

        async def structured(self, prompt, evidence, deadline):
            return {"images": [{"image_id": e.image_id, "match": "yes", "reason": "",
                                "requirements": [{"id": 1, "status": "met"}, {"id": 2, "status": "met"}]}
                               for e in evidence]}

    loader = SimpleNamespace(load_for_image=lambda image_id, *a, **k: SimpleNamespace(
        items=[SimpleNamespace(image_id=image_id, kind="full_image")]))
    verifier = SearchVerifier(SimpleNamespace(search_verify_timeout_s=10),
                              SimpleNamespace(client=Client(), evidence_loader=loader), engine)
    result = await verifier.verify("a woman in white", ["woman in white"], [], ["0.jpg", "1.jpg"])
    assert {v["match"] for v in result["verdicts"].values()} == {"partial"}
    assert all(any(c["note"] == "chưa chỉ ra vị trí bằng chứng" for c in v["requirements"])
               for v in result["verdicts"].values())



def test_two_described_people_in_one_place_is_not_a_full_match():
    from app.search_verify import enforce_grounding
    reqs = requirements_for(["man in a blue shirt", "man in a gray sweater"], [], "Two men")
    box = [0.5, 0.1, 0.6, 0.4]
    verdict = {"match": "yes", "reason": "", "boxes": [], "requirements": [
        {"id": 1, "status": "met", "note": "", "box": None},
        {"id": 2, "status": "met", "note": "", "box": box},
        {"id": 3, "status": "met", "note": "", "box": [0.51, 0.1, 0.61, 0.41]}]}
    out = enforce_grounding(verdict, reqs)
    assert out["match"] == "partial"
    assert {c["status"] for c in out["requirements"][1:]} == {"unclear"}


def test_each_close_up_must_confirm_its_own_claim():
    from app.search_verify import apply_crop_results
    verdict = {"match": "yes", "reason": "", "boxes": [], "requirements": [
        {"id": 1, "status": "met", "note": "", "box": None},
        {"id": 2, "status": "met", "note": "", "box": [0.1, 0.1, 0.2, 0.3]},
        {"id": 3, "status": "met", "note": "", "box": [0.4, 0.1, 0.5, 0.3]}]}
    out = apply_crop_results(verdict, {2: ("met", "áo xanh"), 3: ("violated", "tô rỗng, không có cà chua")})
    assert out["match"] == "no" and out["zoom"]["status"] == "violated"
    assert out["requirements"][2]["status"] == "violated"
    assert apply_crop_results(verdict, {2: ("met", ""), 3: ("met", "")})["match"] == "yes"
