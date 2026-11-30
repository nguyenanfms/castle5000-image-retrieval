from scripts.benchmark_kis_regions import select_boxes
from scripts.benchmark_qa_evidence import classify


def test_region_priority_and_dedup_leave_room_for_objects():
    def box(kind, coords, confidence):
        return {"kind": kind, "box": coords, "confidence": confidence}

    person = box("person", [0, 0, 0.3, 0.3], 0.9)
    repeat = box("object", [0.01, 0, 0.3, 0.3], 0.99)
    objects = [box("object", [x, 0.5, x + 0.1, 0.6], 0.8) for x in (0.1, 0.3, 0.5, 0.7)]
    assert select_boxes([repeat, person, *objects]) == [person, *objects[:3]]


def test_qa_scoring_separates_empty_answer_from_uncorroborated_and_equivalent_answers():
    for text, answers, expected in (
        ("trái", [], "unsupported"),
        ("Một tấm thớt màu đỏ.", ["thớt màu đỏ"], "correct"),
        ("Không.", ["không"], "correct"),
        ("ba người", ["ba"], "correct"),
    ):
        assert classify({"review": {"status": "supported", "answer": text}}, answers) == expected
    assert classify({"review": {"status": "unclear", "answer": "trái"}}, []) == "abstain"
    assert classify({"error": "HTTP 504: budget"}, ["3"]) == "timeout"
