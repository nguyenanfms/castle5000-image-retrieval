import pytest

from app.schemas import SearchCondition, SearchResultItem
from app.search_conditions import check_constraint, rank_checked_shortlist


LEFT = [0.1, 0.1, 0.35, 0.4]
RIGHT = [0.52, 0.1, 0.76, 0.4]
PERSON = {"label": "person", "box": LEFT, "score": .83}


def test_person_exclusion_filters_violations_and_does_not_backfill_unchecked_images():
    condition = SearchCondition(kind="absent", subject="people")
    ranking = [{"id": name, "score": score} for name, score in [("occupied", .9), ("uncertain", .8), ("tail", .7)]]
    detections = {"occupied": [PERSON], "uncertain": [{**PERSON, "score": .45}]}
    result, checked = rank_checked_shortlist(None, ranking, [], [condition], 2, .2, .25, detections)
    assert checked == 2
    assert [row["id"] for row in result] == ["uncertain"]
    assert result[0]["clip_rank"] == 2
    item = SearchResultItem.model_validate({**result[0], "thumb": "/thumbs/uncertain"})
    assert item.conditions[0].status == "unknown"
    excluded = check_constraint(condition, {}, detections["occupied"])
    assert excluded["status"] == "violated"
    assert excluded["evidence"][0]["box"] == LEFT
    assert rank_checked_shortlist(None, ranking, [], [condition], 1, .2, .25, detections) == ([], 1)


def test_extends_past_initial_shortlist_when_not_enough_images_survive():
    condition = SearchCondition(kind="absent", subject="person")
    ranking = [{"id": str(i), "score": 1.0} for i in range(10)]
    detections = {str(i): [PERSON] for i in [0, 1, 2, 4, 5, 6, 7, 8, 9]}

    rows, checked = rank_checked_shortlist(None, ranking, [], [condition], 2, .2, .25, detections, target_k=1)
    assert checked == 6
    assert [(row["id"], row["clip_rank"]) for row in rows] == [("3", 4)]
    assert rows[0]["conditions"][0]["status"] == "unknown"

    rows, checked = rank_checked_shortlist(None, ranking, [], [condition], 2, .2, .25, detections, target_k=2)
    assert checked == len(ranking)
    assert [row["id"] for row in rows] == ["3"]


def test_verified_conditions_rank_first_and_any_violation_removes_the_image():
    conditions = [
        SearchCondition(kind="at_least", subject="person", count=1),
        SearchCondition(kind="at_most", subject="cup", count=1),
    ]
    ranking = [{"id": name, "score": 1.0} for name in ["over_limit", "uncertain", "people"]]
    detections = {
        "over_limit": [PERSON, {"label": "cup", "box": LEFT, "score": .9},
                       {"label": "cup", "box": RIGHT, "score": .9}],
        "uncertain": [],
        "people": [PERSON],
    }
    # Only the minimum count is verifiable here. The remaining upper bounds are unknown.
    rows, _ = rank_checked_shortlist(None, ranking, [], conditions, 3, .2, .25, detections)
    assert {row["id"] for row in rows} == {"uncertain", "people"}

    rows, _ = rank_checked_shortlist(None, ranking, [], conditions[:1], 3, .2, 0, detections)
    assert [row["id"] for row in rows] == ["over_limit", "people", "uncertain"]
    assert [row["conditions"][0]["status"] for row in rows] == ["met", "met", "unknown"]


def test_count_uses_distinct_boxes_and_reports_a_lower_bound():
    repeated = {**PERSON, "box": [.14, .14, .25, .27]}
    elsewhere = {**PERSON, "box": RIGHT}
    detections = [PERSON, repeated, elsewhere]
    result = check_constraint(SearchCondition(kind="at_least", subject="person", count=2), {}, detections)
    assert (result["status"], result["observed_count"]) == ("met", 2)
    assert check_constraint(SearchCondition(kind="exactly", subject="person", count=2), {}, detections)["status"] == "unknown"
    assert check_constraint(SearchCondition(kind="at_most", subject="person", count=1), {}, detections)["status"] == "violated"
    assert check_constraint(SearchCondition(kind="absent", subject="woman"), {}, detections)["status"] == "unknown"


@pytest.mark.parametrize("kind,status", [("left_of", "met"), ("right_of", "unknown")])
def test_position_requires_distinct_localized_objects(kind, status):
    condition = SearchCondition(kind=kind, subject="cup", target="faucet")
    regions = {"cup": {"supported": True, "box": LEFT}, "faucet": {"supported": True, "box": RIGHT}}
    assert check_constraint(condition, regions, [])["status"] == status
    regions["faucet"]["box"] = LEFT
    assert check_constraint(condition, regions, [])["status"] == "unknown"


def test_object_presence_alone_cannot_confirm_an_action():
    condition = SearchCondition(kind="action", subject="the striped-shirt man opens the refrigerator")
    result = check_constraint(condition, {"refrigerator": {"supported": True, "box": LEFT}}, [PERSON])
    assert result["status"] == "unknown" and result["reason"] == "action_unconfirmed"



def test_absent_person_uses_person_regions_without_detector():
    from app.schemas import SearchCondition
    condition = SearchCondition(kind="absent", subject="people")
    seen = check_constraint(condition, {}, None, [[.1, .1, .3, .9]])
    assert seen["status"] == "violated" and seen["evidence"][0]["box"] == [.1, .1, .3, .9]
    # No person region is not proof of absence: region proposals miss about half the people.
    assert check_constraint(condition, {}, None, [])["reason"] == "absence_unconfirmed"
    assert check_constraint(condition, {}, None, None)["reason"] == "detector_unavailable"
    ranking = [{"id": "busy", "score": .9}, {"id": "empty", "score": .8}]
    rows, _ = rank_checked_shortlist(None, ranking, [], [condition], 2, .2, .25, {},
                                     person_regions={"busy": [[.1, .1, .3, .9]]})
    assert [row["id"] for row in rows] == ["empty"]
