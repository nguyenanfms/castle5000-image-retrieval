import numpy as np

from scripts.benchmark_kis_metadata import StructuredMetadata, distinct_assignment, normalize, people_clauses


def test_two_roles_cannot_use_the_same_metadata_person():
    scores = np.array([[[0.9, 0.9], [0.0, 0.0]],
                       [[0.9, 0.0], [0.0, 0.9]]], dtype=np.float32)
    np.testing.assert_allclose(distinct_assignment(scores), [0.45, 0.9])


def test_clause_uses_holding_and_position_of_the_mentioned_person():
    clauses = people_clauses(normalize("A man in gray on the left holds a red mug, while a man in blue stands at the sink"))
    assert len(clauses) == 2
    assert clauses[0]["clothes"] == "grey"
    assert clauses[0]["position"] == "left"
    assert clauses[0]["holding"] == "a red mug"
    assert clauses[1]["clothes"] == "blue"
    assert clauses[1]["position"] == "at the sink"
    assert not clauses[1]["holding"]


def test_clothing_article_stays_with_first_person_and_another_gets_own_role():
    camera = people_clauses(normalize("a man in a gray sweater facing a man dressed in black"))
    assert [person["clothes"] for person in camera] == ["grey sweater", "black"]
    cloth = people_clauses(normalize("one man leans over the kitchen sink and another holds a cloth"))
    assert [person["holding"] for person in cloth] == ["", "a cloth"]


def test_holding_must_have_object_evidence_on_the_right_person():
    class WordMatch:
        def __init__(self, docs):
            self.docs = [set(doc) for doc in docs]

        def scores(self, query):
            return np.array([len(doc.intersection(query)) for doc in self.docs], dtype=np.float32)

        def ceiling(self, query):
            return len(set(query))

    def person(color, holding):
        return {"upper_clothing": f"{color} shirt", "lower_clothing": "", "headwear": "",
                "position": "", "action": "", "posture": "", "holding": holding}

    pairs = [[person("grey", ["red mug"]), person("blue", [])],
             [person("grey", []), person("blue", ["red mug"])],
             [person("grey", ["red board"]), person("blue", [])]]
    rows = [{"caption": "", "activity": "", "objects": [], "visible_text": [], "people": pair}
            for pair in pairs]
    docs = StructuredMetadata(rows, WordMatch, str.split)
    same, ownership = docs.person_scores([
        {"clothes": "grey shirt", "position": "", "action": "", "holding": "red mug"},
        {"clothes": "blue shirt", "position": "", "action": "", "holding": ""},
    ])
    np.testing.assert_allclose(same, [1, 1, 1])
    np.testing.assert_allclose(ownership, [0.125, 0, 0])
