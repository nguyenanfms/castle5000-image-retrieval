import numpy as np
import pytest

from app.search import IndexNotBuiltError, VectorIndex


def _make_index(vectors: np.ndarray):
    import faiss

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors.astype("float32"))
    return index


def _unit(v: list[float]) -> np.ndarray:
    arr = np.array(v, dtype="float32")
    return arr / np.linalg.norm(arr)


def test_search_vector_orders_by_score_desc():
    ids = ["a.jpg", "b.jpg", "c.jpg"]
    # b is closest to the query direction, then a, then c (orthogonal-ish)
    vectors = np.stack([_unit([1, 0.2]), _unit([1, 0]), _unit([0, 1])])
    index = VectorIndex(_make_index(vectors), ids)

    query = _unit([1, 0]).reshape(1, -1)
    results = index.search_vector(query, k=3)

    assert [r["id"] for r in results] == ["b.jpg", "a.jpg", "c.jpg"]
    # scores should be non-increasing
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_search_vector_respects_k_limit():
    ids = [f"{i}.jpg" for i in range(10)]
    vectors = np.stack([_unit([1, i * 0.01]) for i in range(10)])
    index = VectorIndex(_make_index(vectors), ids)

    query = _unit([1, 0]).reshape(1, -1)
    results = index.search_vector(query, k=3)

    assert len(results) == 3


def test_search_vector_k_larger_than_corpus_is_capped():
    ids = ["a.jpg", "b.jpg"]
    vectors = np.stack([_unit([1, 0]), _unit([0, 1])])
    index = VectorIndex(_make_index(vectors), ids)

    query = _unit([1, 0]).reshape(1, -1)
    results = index.search_vector(query, k=100)

    assert len(results) == 2


def test_has_id():
    ids = ["x.jpg", "y.jpg"]
    vectors = np.stack([_unit([1, 0]), _unit([0, 1])])
    index = VectorIndex(_make_index(vectors), ids)

    assert index.has_id("x.jpg")
    assert not index.has_id("z.jpg")


def test_mismatched_index_and_ids_raises():
    ids = ["x.jpg"]
    vectors = np.stack([_unit([1, 0]), _unit([0, 1])])
    with pytest.raises(IndexNotBuiltError):
        VectorIndex(_make_index(vectors), ids)


def test_load_missing_files_raises(tmp_path):
    with pytest.raises(IndexNotBuiltError):
        VectorIndex.load(tmp_path / "index.faiss", tmp_path / "ids.json")


def _engine_with_person_regions(vectors, records):
    from types import SimpleNamespace
    import numpy as np
    from app.search import SearchEngine
    engine = SearchEngine.__new__(SearchEngine)
    engine.settings = SimpleNamespace(embed_model_name='m', embed_pretrained='p')
    rows = {}
    for row, record in enumerate(records):
        rows.setdefault(record['id'], []).append(row)
    engine.region_index = SimpleNamespace(records=records, rows_by_image=rows, model_name='m', pretrained='p',
                                          vectors=np.asarray(vectors, dtype=np.float32))
    return engine


def test_diverse_person_images_prefers_images_with_new_people():
    a, b = [1.0, 0.0], [0.0, 1.0]
    records = [{'id': 'x1', 'kind': 'person', 'box': [0, 0, .5, .5]},
               {'id': 'x2', 'kind': 'person', 'box': [0, 0, .5, .5]},
               {'id': 'x3', 'kind': 'person', 'box': [0, 0, .5, .5]}]
    engine = _engine_with_person_regions([a, a, b], records)
    # x2 repeats the person of x1; x3 shows someone new and moves ahead of x2.
    assert engine.diverse_person_images(['x1', 'x2', 'x3', 'x4'], 3, .76) == ['x1', 'x3', 'x2']
    # A different vector space (other model) keeps the retrieval order.
    engine.region_index.model_name = 'other'
    assert engine.diverse_person_images(['x1', 'x2', 'x3'], 2, .76) == ['x1', 'x2']


def test_indexed_crop_vector_reuses_only_near_identical_boxes():
    records = [{'id': 'x1', 'kind': 'person', 'box': [.1, .1, .5, .9]}]
    engine = _engine_with_person_regions([[1.0, 0.0]], records)
    assert engine.indexed_crop_vector('x1', [.1, .1, .5, .9]).tolist() == [1.0, 0.0]
    assert engine.indexed_crop_vector('x1', [.3, .1, .7, .9]) is None
    assert engine.indexed_crop_vector('missing', [.1, .1, .5, .9]) is None
