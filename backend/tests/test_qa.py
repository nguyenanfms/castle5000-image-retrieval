from __future__ import annotations

import asyncio
import io
import json
import time
import unicodedata
from pathlib import Path
from typing import Any

import faiss
import httpx
import numpy as np
import pytest
from PIL import Image

from app.config import Settings
from app.dres_client import DresClient
from app.gateway import DresGateway
from app.main import app
from app.image_metadata import ImageMetadata, MetadataStore
from app.qa import QABusyError, QAError, QAService, _AdmissionController
from app.qa_client import (
    GeminiQAClient,
    MockQAClient,
    ModelOutput,
    OpenAICompatibleQAClient,
    QAInvalidOutputError,
    QATimeoutError,
    QAUnavailableError,
    parse_and_validate_model_output,
)
from app.qa_evidence import EvidenceInput, EvidenceLoader, is_global_counting_question, is_metadata_question
from app.qa_policy import AnswerPolicy, is_unsupported_corpus_scope
from app.qa_query import QAQueryPlanner
from app.ratelimit import RateLimiter
from app.regions import RegionIndex
from app.schemas import QARequest
from app.search import VectorIndex
from app.sessions import SessionStore
from tools.evaluate_qa import validate_benchmark
from tools.mock_dres import EVALUATION_ID, app as mock_dres_app


class FakeSearchEngine:
    """Lightweight in-memory search engine for fast unit/API tests without loading CLIP weights."""

    def __init__(self, ids: list[str], region_index: RegionIndex | None = None):
        dim = 4
        vecs = np.eye(max(len(ids), dim), dim, dtype="float32")[: len(ids)]
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vecs = vecs / norms
        idx = faiss.IndexFlatIP(dim)
        idx.add(vecs)
        self.vector_index = VectorIndex(idx, ids)
        self.region_index = region_index
        self.region_notice = None if region_index else "No region index"
        self.search_calls: list[tuple[str, int, list[str]]] = []

    @property
    def num_images(self) -> int:
        return self.vector_index.num_images

    def has_id(self, image_id: str) -> bool:
        return self.vector_index.has_id(image_id)

    def refresh_regions(self) -> None:
        return None

    async def search(
        self, query: str, k: int, detail_queries: list[str] | None = None
    ) -> tuple[list[dict[str, Any]], int]:
        self.search_calls.append((query, k, list(detail_queries or [])))
        results = [
            {"id": img_id, "score": round(1.0 - idx * 0.05, 4), "matches": []}
            for idx, img_id in enumerate(self.vector_index.ids[:k])
        ]
        return results, 5


def _write_test_jpeg(path: Path, size: tuple[int, int] = (320, 200), exif_orientation: int | None = None) -> None:
    img = Image.new("RGB", size, color=(60, 120, 180))
    if exif_orientation is not None:
        exif = img.getexif()
        exif[0x0112] = exif_orientation  # 0x0112 = Orientation tag
        img.save(path, format="JPEG", exif=exif.tobytes())
    else:
        img.save(path, format="JPEG")


def _test_metadata_store() -> MetadataStore:
    return MetadataStore({
        "08_1002.jpg": ImageMetadata(caption="SECRET_BENCHMARK_CAPTION_DO_NOT_LEAK", people_count_estimate=1,
                                     objects=[{"name": "cup"}]),
        "08_1010.jpg": ImageMetadata(caption="ANOTHER_VLM_CAPTION", people_count_estimate=1),
    }, {"schema": "image-metadata-v1"})


def _setup_test_app(
    tmp_path: Path,
    qa_enabled: bool = True,
    qa_retrieval_enabled: bool = True,
    qa_retrieval_strategy: str = "verified_early_stop",
    qa_rate_limit: int = 6,
    qa_concurrency: int = 1,
    qa_queue_limit: int = 2,
    qa_queue_timeout_s: float = 0.2,
    qa_request_timeout_s: float = 2.0,
    responder=None,
    client_ready: bool = True,
    dres_transport: httpx.AsyncBaseTransport | None = None,
):
    images_dir = tmp_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    ids = ["08_1002.jpg", "08_1010.jpg", "09_1574.jpg"]
    for img_id in ids:
        _write_test_jpeg(images_dir / img_id)

    ids_path = tmp_path / "ids.json"
    ids_path.write_text(json.dumps(ids), encoding="utf-8")
    index_path = tmp_path / "index.faiss"
    index_path.write_bytes(b"fake-faiss")
    settings = Settings(
        dres_base_url="http://mock-dres",
        dres_evaluation_id=EVALUATION_ID,
        session_secret="test-secret",
        session_cookie_secure=False,
        images_dir=images_dir,
        ids_path=ids_path,
        index_path=index_path,
        qa_enabled=qa_enabled,
        qa_retrieval_enabled=qa_retrieval_enabled,
        qa_retrieval_strategy=qa_retrieval_strategy,  # type: ignore[arg-type]
        qa_rate_limit_per_min=qa_rate_limit,
        qa_concurrency=qa_concurrency,
        qa_queue_limit=qa_queue_limit,
        qa_queue_timeout_s=qa_queue_timeout_s,
        qa_request_timeout_s=qa_request_timeout_s,
    )
    engine = FakeSearchEngine(ids)
    meta_store = _test_metadata_store()
    dres_client = DresClient(settings, transport=dres_transport or httpx.ASGITransport(app=mock_dres_app))
    gateway = DresGateway(settings, dres_client, SessionStore(settings))
    mock_qa_client = MockQAClient(
        model_version="test-vlm-v1",
        responder=responder,
        ready=client_ready,
    )
    qa_service = QAService(
        settings=settings,
        search_engine=engine,
        metadata_store=meta_store,
        client=mock_qa_client,
    )

    import app.main as main_mod

    main_mod.settings.session_cookie_secure = False
    app.state.search_engine = engine
    app.state.dres_client = dres_client
    app.state.gateway = gateway
    app.state.search_limiter = RateLimiter(30)
    app.state.submit_limiter = RateLimiter(30)
    app.state.qa_limiter = RateLimiter(qa_rate_limit)
    app.state.qa_service = qa_service
    app.state.qa_local_mode = False
    app.state.ready = True
    return settings, engine, mock_qa_client, qa_service


async def _login_client(client: httpx.AsyncClient) -> None:
    resp = await client.post("/api/login", json={"username": "student", "password": "student"})
    assert resp.status_code == 200


# --- 1. Auth & Input Validation Tests ---


async def test_local_qa_without_dres_and_blocks_competition(tmp_path, monkeypatch):
    import app.main as main_mod

    test_settings, _, _, _ = _setup_test_app(tmp_path)
    monkeypatch.setattr(main_mod.settings, "images_dir", test_settings.images_dir)
    app.state.qa_local_mode = True
    try:
        async def unexpected_dres(*args, **kwargs):
            pytest.fail('Local QA must never call DRES')

        for name in ('login', 'logout', 'current_task', 'submit', 'evaluations', 'server_time'):
            monkeypatch.setattr(app.state.dres_client, name, unexpected_dres)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
            me = await client.get('/api/me')
            assert me.status_code == 200 and me.json()['role'] == 'LOCAL_QA'
            assert (await client.post('/api/login', json={'username': 'unused', 'password': 'unused'})).status_code == 200
            assert (await client.get('/api/task')).json()['running'] is False
            assert (await client.get('/api/evaluations')).json() == []
            assert (await client.post('/api/evaluation/any-run')).status_code == 409
            assert (await client.post('/api/submit', json={'id': '08_1002.jpg'})).status_code == 409
            assert (await client.get('/images/08_1002.jpg')).status_code == 200
            answer = await client.post('/api/qa', json={'mode': 'selected_image', 'question': 'Có gì trong ảnh?', 'image_id': '08_1002.jpg'})
            assert answer.status_code == 200
            assert (await client.post('/api/logout')).status_code == 200

        remote = httpx.ASGITransport(app=app, client=('192.0.2.20', 12345))
        async with httpx.AsyncClient(transport=remote, base_url='http://localhost') as client:
            assert (await client.get('/api/me')).status_code == 403
    finally:
        app.state.qa_local_mode = False


async def test_local_qa_off_keeps_authentication(tmp_path, monkeypatch):
    _setup_test_app(tmp_path)
    monkeypatch.setattr(app.state, 'qa_local_mode', False, raising=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
        assert (await client.get('/api/me')).status_code == 401


async def test_qa_requires_authentication(tmp_path):
    _setup_test_app(tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        r_status = await client.get("/api/qa/status")
        assert r_status.status_code == 401
        assert r_status.json()["code"] == "unauthorized"

        r_qa = await client.post(
            "/api/qa",
            json={
                "mode": "selected_image",
                "question": "Người trong ảnh đang cầm gì?",
                "image_id": "08_1002.jpg",
            },
        )
        assert r_qa.status_code == 401
        assert r_qa.json()["code"] == "unauthorized"


async def test_qa_status_hides_internal_details(tmp_path):
    _setup_test_app(tmp_path, qa_enabled=True, qa_retrieval_enabled=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _login_client(client)
        resp = await client.get("/api/qa/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data == {
            "enabled": True,
            "ready": True,
            "supported_modes": ["selected_image"],
            "max_question_length": 1200,
        }
        assert "base_url" not in data
        assert "api_key" not in data


async def test_qa_input_validation_rejects_invalid_requests(tmp_path):
    _setup_test_app(tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _login_client(client)

        # Whitespace-only question
        r1 = await client.post(
            "/api/qa",
            json={"mode": "selected_image", "question": "   \t\n  ", "image_id": "08_1002.jpg"},
        )
        assert r1.status_code == 422
        assert r1.json()["code"] == "invalid_request"

        # Question exceeds 1200 chars
        r2 = await client.post(
            "/api/qa",
            json={"mode": "selected_image", "question": "a" * 1201, "image_id": "08_1002.jpg"},
        )
        assert r2.status_code == 422

        # Forbidden extra client fields (model, prompt, etc.)
        r3 = await client.post(
            "/api/qa",
            json={
                "mode": "selected_image",
                "question": "Cầm gì?",
                "image_id": "08_1002.jpg",
                "model": "evil-override",
            },
        )
        assert r3.status_code == 422

        # Path traversal / URL in image_id
        for bad_id in ("../08_1002.jpg", "sub/08_1002.jpg", "http://example.com/a.jpg", "C:\\a.jpg"):
            r_bad = await client.post(
                "/api/qa",
                json={"mode": "selected_image", "question": "Cầm gì?", "image_id": bad_id},
            )
            assert r_bad.status_code == 422

        # Mode conflicts: selected_image with retrieval_query, retrieval_qa with image_id
        r4 = await client.post(
            "/api/qa",
            json={
                "mode": "selected_image",
                "question": "Cầm gì?",
                "image_id": "08_1002.jpg",
                "retrieval_query": "a person",
            },
        )
        assert r4.status_code == 422

        r5 = await client.post(
            "/api/qa",
            json={
                "mode": "retrieval_qa",
                "question": "Người mặc áo đỏ đang cầm gì?",
                "image_id": "08_1002.jpg",
            },
        )
        assert r5.status_code == 422


async def test_qa_unknown_image_returns_404(tmp_path):
    _setup_test_app(tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _login_client(client)
        resp = await client.post(
            "/api/qa",
            json={
                "mode": "selected_image",
                "question": "Người trong ảnh đang cầm gì?",
                "image_id": "99_9999.jpg",
            },
        )
        assert resp.status_code == 404
        assert resp.json()["code"] == "unknown_image"


async def test_qa_mode_disabled_and_service_unavailable(tmp_path):
    _setup_test_app(tmp_path, qa_enabled=True, qa_retrieval_enabled=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _login_client(client)
        r_mode = await client.post(
            "/api/qa",
            json={"mode": "retrieval_qa", "question": "Người mặc áo đỏ đang cầm gì?"},
        )
        assert r_mode.status_code == 409
        assert r_mode.json()["code"] == "qa_mode_disabled"

    _setup_test_app(tmp_path, qa_enabled=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _login_client(client)
        r_unavail = await client.post(
            "/api/qa",
            json={
                "mode": "selected_image",
                "question": "Người trong ảnh đang cầm gì?",
                "image_id": "08_1002.jpg",
            },
        )
        assert r_unavail.status_code == 503
        assert r_unavail.json()["code"] == "qa_unavailable"


async def test_qa_rate_limit_includes_retry_after_and_counts_cache_hits(tmp_path):
    _setup_test_app(tmp_path, qa_rate_limit=2)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _login_client(client)
        payload = {
            "mode": "selected_image",
            "question": "Người trong ảnh đang cầm gì?",
            "image_id": "08_1002.jpg",
        }
        r1 = await client.post("/api/qa", json=payload)
        assert r1.status_code == 200
        assert r1.json()["cache_hit"] is False

        # Second request is a cache hit, still counts toward rate limit
        r2 = await client.post("/api/qa", json=payload)
        assert r2.status_code == 200
        assert r2.json()["cache_hit"] is True

        # Third request exceeds limit of 2/min
        r3 = await client.post("/api/qa", json=payload)
        assert r3.status_code == 429
        assert r3.json()["code"] == "qa_rate_limited"
        assert "Retry-After" in r3.headers
        assert int(r3.headers["Retry-After"]) >= 1


# --- 2. Evidence Loader Tests ---


def test_evidence_loader_exif_orientation_and_crops_and_metadata_isolation(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    # Create a 200x400 image with EXIF Orientation=6 (90° CW -> becomes 400x200)
    _write_test_jpeg(images_dir / "08_1002.jpg", size=(200, 400), exif_orientation=6)
    meta_store = _test_metadata_store()

    loader = EvidenceLoader(
        images_dir=images_dir,
        has_id_fn=lambda x: x == "08_1002.jpg",
        metadata_store=meta_store,
        max_side=300,
        max_crops=2,
    )
    regions = [
        {"id": "08_1002.jpg", "box": [0.1, 0.1, 0.4, 0.4], "confidence": 0.9, "kind": "person"},
        {"id": "08_1002.jpg", "box": [0.12, 0.12, 0.41, 0.41], "confidence": 0.85, "kind": "person"},  # high IoU overlap -> skipped
        {"id": "08_1002.jpg", "box": [0.5, 0.5, 0.8, 0.8], "confidence": 0.8, "kind": "object"},
        {"id": "08_1002.jpg", "box": [0.0, 0.0, 0.95, 0.95], "confidence": 0.95, "kind": "person"},  # near-full image -> skipped
    ]

    # Visual question: should include full image + 2 non-overlapping crops, and NO metadata leakage
    bundle_vis = loader.load_for_image("08_1002.jpg", "Người trong ảnh đang cầm gì?", "e1", regions, True)
    assert bundle_vis.natural_width == 400
    assert bundle_vis.natural_height == 200
    assert len(bundle_vis.items) == 3
    assert bundle_vis.items[0].kind == "full_image"
    assert bundle_vis.items[0].metadata_text is None
    assert bundle_vis.items[1].kind == "crop"
    assert bundle_vis.items[1].box == [0.1, 0.1, 0.4, 0.4]
    assert bundle_vis.items[2].kind == "crop"
    assert bundle_vis.items[2].box == [0.5, 0.5, 0.8, 0.8]

    # Counting question: must NOT attach supplementary crops (to avoid double counting overlapping crops)
    bundle_count = loader.load_for_image("08_1002.jpg", "Có bao nhiêu người trong ảnh?", "e1", regions, True)
    assert len(bundle_count.items) == 1
    assert bundle_count.items[0].kind == "full_image"

    # Metadata question: exposes ONLY provenance from the frame name (hour, clock), never the VLM caption
    bundle_meta = loader.load_for_image("08_1002.jpg", "Ảnh này chụp lúc mấy giờ?", "e1", regions, False)
    meta_txt = bundle_meta.items[0].metadata_text
    assert meta_txt is not None
    assert "hour=8" in meta_txt
    assert "clock=08:16:42" in meta_txt
    assert "SECRET_BENCHMARK_CAPTION_DO_NOT_LEAK" not in meta_txt
    assert "cup" not in meta_txt
    assert bundle_meta.items[0].source == "metadata"


# --- 3. Model Adapter & Policy Tests ---


def test_parse_and_validate_model_output_strictness():
    # Valid JSON wrapped in markdown code fence
    valid_raw = """```json
    {
      "context_match": "yes",
      "answerability": "answerable",
      "answer": "Một chiếc cốc.",
      "evidence_ids": ["e1"],
      "reason_code": null
    }
    ```"""
    out = parse_and_validate_model_output(valid_raw)
    assert out.answer == "Một chiếc cốc."
    assert out.evidence_ids == ["e1"]

    # Missing required field -> QAInvalidOutputError (never fabricated)
    with pytest.raises(QAInvalidOutputError):
        parse_and_validate_model_output('{"context_match": "yes", "answerability": "answerable"}')

    # Invalid enum value -> QAInvalidOutputError
    with pytest.raises(QAInvalidOutputError):
        parse_and_validate_model_output(
            '{"context_match": "maybe", "answerability": "answerable", "answer": "x", "evidence_ids": ["e1"]}'
        )

    # Answerable with null/empty answer -> QAInvalidOutputError
    with pytest.raises(QAInvalidOutputError):
        parse_and_validate_model_output(
            '{"context_match": "yes", "answerability": "answerable", "answer": "   ", "evidence_ids": ["e1"]}'
        )


async def test_qa_rejects_hallucinated_evidence_id_outside_input(tmp_path):
    def bad_evidence_responder(q, lang, ev, deadline):
        return {
            "context_match": "yes",
            "answerability": "answerable",
            "answer": "Một chiếc cốc",
            "evidence_ids": ["e999_hallucinated"],
            "reason_code": None,
        }

    _setup_test_app(tmp_path, responder=bad_evidence_responder)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _login_client(client)
        resp = await client.post(
            "/api/qa",
            json={
                "mode": "selected_image",
                "question": "Người trong ảnh đang cầm gì?",
                "image_id": "08_1002.jpg",
            },
        )
        assert resp.status_code == 502
        assert resp.json()["code"] == "qa_invalid_output"


async def test_qa_timeout_returns_504_not_insufficient_evidence(tmp_path):
    def slow_responder(q, lang, ev, deadline):
        raise QATimeoutError("Upstream VLM timed out")

    _setup_test_app(tmp_path, responder=slow_responder)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _login_client(client)
        resp = await client.post(
            "/api/qa",
            json={
                "mode": "selected_image",
                "question": "Người trong ảnh đang cầm gì?",
                "image_id": "08_1002.jpg",
            },
        )
        assert resp.status_code == 504
        assert resp.json()["code"] == "qa_timeout"


async def test_qa_unsupported_corpus_scope_refused_cleanly(tmp_path):
    _, _, mock_client, _ = _setup_test_app(tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _login_client(client)
        resp = await client.post(
            "/api/qa",
            json={
                "mode": "selected_image",
                "question": "Tổng cộng bao nhiêu lần trong cả ngày người này mở tủ lạnh trong toàn bộ 5000 ảnh?",
                "image_id": "08_1002.jpg",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "insufficient_evidence"
        assert body["reason_code"] == "unsupported_scope"
        assert body["answer"] is None
        # Did not even need to invoke VLM for out-of-scope corpus-wide statistical query
        assert len(mock_client.calls) == 0


async def test_openai_compatible_and_gemini_clients_via_mock_transport():
    ev = [
        EvidenceInput(
            evidence_id="e1",
            image_id="08_1002.jpg",
            image_bytes=b"\xff\xd8\xff\xe0fakejpeg",
        )
    ]

    async def openai_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers.get("Authorization") == "Bearer test-key"
        assert "Cookie" not in request.headers
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "context_match": "yes",
                                    "answerability": "answerable",
                                    "answer": "Một cái ly",
                                    "evidence_ids": ["e1"],
                                    "reason_code": None,
                                }
                            )
                        }
                    }
                ]
            },
        )

    oai_client = OpenAICompatibleQAClient(
        base_url="http://vlm-internal/v1",
        api_key="test-key",
        model="qwen2.5-vl",
        transport=httpx.MockTransport(openai_handler),
    )
    out = await oai_client.answer("Cầm gì?", "vi", ev, time.monotonic() + 5.0)
    assert out.answer == "Một cái ly"
    await oai_client.aclose()

    async def gemini_handler(request: httpx.Request) -> httpx.Response:
        assert "generateContent" in request.url.path
        assert request.url.params.get("key") == "gem-key"
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "context_match": "yes",
                                            "answerability": "insufficient",
                                            "answer": None,
                                            "evidence_ids": ["e1"],
                                            "reason_code": "not_visible",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    gem_client = GeminiQAClient(
        api_key="gem-key",
        model="gemini-2.0-flash",
        transport=httpx.MockTransport(gemini_handler),
    )
    out_gem = await gem_client.answer("What is hidden?", "en", ev, time.monotonic() + 5.0)
    assert out_gem.answerability == "insufficient"
    assert out_gem.reason_code == "not_visible"
    await gem_client.aclose()


# --- 4. Query Planner & Retrieval QA Tests ---


def test_query_planner_preserves_attributes_negations_and_detects_missing_context():
    planner = QAQueryPlanner()

    # Context extraction from Vietnamese question without guessing target object
    p1 = planner.plan("Người mặc áo đỏ trong nhà bếp đang cầm gì?")
    assert p1.sufficient_context is True
    assert "red" in p1.search_query.lower()
    assert "shirt" in p1.search_query.lower()
    assert "kitchen" in p1.search_query.lower()
    assert p1.original_question == "Người mặc áo đỏ trong nhà bếp đang cầm gì?"

    # Preserves negation
    p2 = planner.plan("Người đàn ông không đội mũ đang cầm gì?")
    assert p2.sufficient_context is True
    assert "not wearing a hat" in p2.search_query.lower()

    # English question context extraction
    p3 = planner.plan("What is the woman wearing a green jacket holding?")
    assert p3.sufficient_context is True
    assert "woman wearing a green jacket" in p3.search_query.lower()

    # Missing context (pronoun/generic only, no retrieval_query)
    for vague_q in ("Người đó đang cầm gì?", "Người trong ảnh đang làm gì?", "What is he holding?"):
        p_vague = planner.plan(vague_q)
        assert p_vague.sufficient_context is False


async def test_retrieval_qa_missing_context_returns_ambiguous(tmp_path):
    _setup_test_app(tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _login_client(client)
        resp = await client.post(
            "/api/qa",
            json={"mode": "retrieval_qa", "question": "Người đó đang cầm gì?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ambiguous"
        assert data["reason_code"] == "missing_context"
        assert data["searched_count"] == 0
        assert data["examined_count"] == 0


async def test_retrieval_qa_conflicting_candidates_returns_alternatives_with_sources(tmp_path):
    def conflicting_responder(q, lang, ev, deadline):
        img_id = ev[0].image_id
        eid = ev[0].evidence_id
        if img_id == "08_1002.jpg":
            return ModelOutput(
                context_match="yes",
                answerability="answerable",
                answer="Một chiếc cốc đỏ",
                evidence_ids=[eid],
            )
        if img_id == "08_1010.jpg":
            return ModelOutput(
                context_match="yes",
                answerability="answerable",
                answer="Một chiếc điện thoại đen",
                evidence_ids=[eid],
            )
        return ModelOutput(
            context_match="no",
            answerability="insufficient",
            answer=None,
            evidence_ids=[eid],
            reason_code="no_relevant_image",
        )

    _setup_test_app(tmp_path, responder=conflicting_responder, qa_retrieval_strategy="consensus")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _login_client(client)
        resp = await client.post(
            "/api/qa",
            json={
                "mode": "retrieval_qa",
                "question": "Người mặc áo đỏ đang cầm gì?",
                "retrieval_query": "a person wearing a red shirt",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ambiguous"
        assert body["reason_code"] == "conflicting_candidates"
        assert body["answer"] is None
        assert len(body["alternatives"]) == 2
        alt_answers = {alt["answer"] for alt in body["alternatives"]}
        assert alt_answers == {"Một chiếc cốc đỏ", "Một chiếc điện thoại đen"}
        alt_sources = {alt["evidence"][0]["image_id"] for alt in body["alternatives"]}
        assert alt_sources == {"08_1002.jpg", "08_1010.jpg"}


async def test_retrieval_qa_partial_budget_downgrades_answered_and_skips_cache(tmp_path):
    call_count = 0

    def budget_exhausting_responder(q, lang, ev, deadline):
        nonlocal call_count
        call_count += 1
        eid = ev[0].evidence_id
        if call_count == 1:
            return ModelOutput(
                context_match="yes",
                answerability="answerable",
                answer="Một chiếc cốc xanh",
                evidence_ids=[eid],
            )
        # Second candidate exceeds deadline
        raise QATimeoutError()

    _, _, _, qa_service = _setup_test_app(
        tmp_path,
        responder=budget_exhausting_responder,
        qa_retrieval_strategy="consensus",
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _login_client(client)
        resp = await client.post(
            "/api/qa",
            json={
                "mode": "retrieval_qa",
                "question": "Người mặc áo đỏ đang cầm gì?",
                "retrieval_query": "a person wearing a red shirt",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["partial"] is True
        assert body["searched_count"] == 3
        assert body["examined_count"] == 1
        # Must NOT return definitive 'answered' when partial=True
        assert body["status"] == "ambiguous"
        assert body["reason_code"] == "partial_budget_exceeded"
        assert body["alternatives"][0]["answer"] == "Một chiếc cốc xanh"
        # Partial results must not be cached
        assert len(qa_service.cache._store) == 0


async def test_early_stop_returns_single_answer_and_stops_after_confirmation(tmp_path):
    call_count = 0

    def early_stop_responder(q, lang, ev, deadline):
        nonlocal call_count
        call_count += 1
        img_id = ev[0].image_id
        eid = ev[0].evidence_id
        if img_id == "08_1002.jpg":
            return ModelOutput(
                context_match="yes",
                answerability="answerable",
                answer="Người bên trái đang cầm một chiếc cốc.",
                evidence_ids=[eid],
            )
        return ModelOutput(
            context_match="no",
            answerability="insufficient",
            answer=None,
            evidence_ids=[eid],
            reason_code="no_relevant_image",
        )

    _setup_test_app(tmp_path, responder=early_stop_responder)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _login_client(client)
        resp = await client.post(
            "/api/qa",
            json={
                "mode": "retrieval_qa",
                "question": "Người mặc áo đỏ đang cầm gì?",
                "retrieval_query": "a person wearing a red shirt",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "answered"
        assert body["answer"] == "Người bên trái đang cầm một chiếc cốc."
        assert body["alternatives"] == []
        assert body["note"] is None
        assert body["examined_count"] == 2
        assert call_count == 2
        assert [e["image_id"] for e in body["evidence"]] == ["08_1002.jpg"]


async def test_early_stop_skips_unclear_and_no_context(tmp_path):
    def skip_unclear_responder(q, lang, ev, deadline):
        img_id = ev[0].image_id
        eid = ev[0].evidence_id
        if img_id == "08_1002.jpg":
            return ModelOutput(
                context_match="unclear",
                answerability="answerable",
                answer="Không chắc chắn",
                evidence_ids=[eid],
            )
        if img_id == "08_1010.jpg":
            return ModelOutput(
                context_match="yes",
                answerability="answerable",
                answer="Một chiếc bình giữ nhiệt màu bạc.",
                evidence_ids=[eid],
            )
        return ModelOutput(
            context_match="no",
            answerability="insufficient",
            answer=None,
            evidence_ids=[eid],
            reason_code="no_relevant_image",
        )

    _setup_test_app(tmp_path, responder=skip_unclear_responder)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _login_client(client)
        resp = await client.post(
            "/api/qa",
            json={
                "mode": "retrieval_qa",
                "question": "Người mặc áo đỏ đang cầm gì?",
                "retrieval_query": "a person wearing a red shirt",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "answered"
        assert body["answer"] == "Một chiếc bình giữ nhiệt màu bạc."
        assert [e["image_id"] for e in body["evidence"]] == ["08_1010.jpg"]


async def test_early_stop_conflict_abstains(tmp_path):
    def conflict_responder(q, lang, ev, deadline):
        img_id = ev[0].image_id
        eid = ev[0].evidence_id
        if img_id == "08_1002.jpg":
            return ModelOutput(
                context_match="yes",
                answerability="answerable",
                answer="Một chiếc cốc đỏ.",
                evidence_ids=[eid],
            )
        if img_id == "08_1010.jpg":
            return ModelOutput(
                context_match="yes",
                answerability="answerable",
                answer="Một chiếc điện thoại đen.",
                evidence_ids=[eid],
            )
        return ModelOutput(
            context_match="no",
            answerability="insufficient",
            answer=None,
            evidence_ids=[eid],
            reason_code="no_relevant_image",
        )

    _setup_test_app(tmp_path, responder=conflict_responder)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _login_client(client)
        resp = await client.post(
            "/api/qa",
            json={
                "mode": "retrieval_qa",
                "question": "Người mặc áo đỏ đang cầm gì?",
                "retrieval_query": "a person wearing a red shirt",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ambiguous"
        assert body["answer"] is None
        assert body["alternatives"] == []
        assert body["reason_code"] == "conflicting_candidates"
        assert [e["image_id"] for e in body["evidence"]] == ["08_1002.jpg", "08_1010.jpg"]
        assert body["examined_count"] == 2


async def test_early_stop_no_answer_returns_short_insufficient(tmp_path):
    def no_answer_responder(q, lang, ev, deadline):
        eid = ev[0].evidence_id
        return ModelOutput(
            context_match="yes",
            answerability="insufficient",
            answer=None,
            evidence_ids=[eid],
            reason_code="not_visible",
        )

    _setup_test_app(tmp_path, responder=no_answer_responder)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _login_client(client)
        resp = await client.post(
            "/api/qa",
            json={
                "mode": "retrieval_qa",
                "question": "Người mặc áo đỏ đang cầm gì?",
                "retrieval_query": "a person wearing a red shirt",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "insufficient_evidence"
        assert body["message"] == "Ảnh chưa đủ rõ để xác định."


async def test_early_stop_partial_not_cached(tmp_path):
    call_count = 0

    def partial_responder(q, lang, ev, deadline):
        nonlocal call_count
        call_count += 1
        eid = ev[0].evidence_id
        if call_count == 1:
            return ModelOutput(
                context_match="yes",
                answerability="answerable",
                answer="Một chiếc cốc xanh.",
                evidence_ids=[eid],
            )
        raise QATimeoutError()

    _, _, _, qa_service = _setup_test_app(tmp_path, responder=partial_responder)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _login_client(client)
        resp = await client.post(
            "/api/qa",
            json={
                "mode": "retrieval_qa",
                "question": "Người mặc áo đỏ đang cầm gì?",
                "retrieval_query": "a person wearing a red shirt",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "answered"
        assert body["answer"] == "Một chiếc cốc xanh."
        assert body["partial"] is True
        assert body["note"] is not None
        assert len(qa_service.cache._store) == 0


# --- 5. Concurrency & Admission Controller Tests ---


async def test_admission_controller_queue_limit_and_timeout_and_release():
    controller = _AdmissionController(concurrency=1, queue_limit=1)

    # First request acquires active slot immediately
    await controller.acquire(timeout_s=1.0)
    assert controller.active_count == 1
    assert controller.waiting_count == 0

    # Second request enters the waiting queue (limit=1)
    waiter_task = asyncio.create_task(controller.acquire(timeout_s=2.0))
    await asyncio.sleep(0.02)
    assert controller.waiting_count == 1

    # Third request sees queue full -> raises QABusyError immediately
    with pytest.raises(QABusyError):
        await controller.acquire(timeout_s=1.0)

    # Release first slot -> transfers ownership to waiter_task
    controller.release()
    await waiter_task
    assert controller.active_count == 1
    assert controller.waiting_count == 0

    # Fourth request times out waiting in queue
    with pytest.raises(QABusyError):
        await controller.acquire(timeout_s=0.05)

    # Release second slot -> active returns to 0
    controller.release()
    assert controller.active_count == 0
    assert controller.waiting_count == 0


# --- 6. Cache Isolation & Invalidation Tests ---


async def test_cache_key_normalizes_unicode_and_isolates_versions_and_scope(tmp_path):
    _, _, mock_client, qa_service = _setup_test_app(tmp_path, qa_rate_limit=50)

    q_nfc = unicodedata.normalize("NFC", "Người trong ảnh cầm gì?")
    q_nfd = unicodedata.normalize("NFD", "Người trong ảnh cầm gì?")

    req1 = QARequest(mode="selected_image", question=q_nfc, image_id="08_1002.jpg")
    req2 = QARequest(mode="selected_image", question=q_nfd, image_id="08_1002.jpg")

    r1 = await qa_service.answer(req1, access_scope="participant")
    assert r1.cache_hit is False
    assert len(mock_client.calls) == 1

    # NFD input normalizes to NFC and hits cache
    r2 = await qa_service.answer(req2, access_scope="participant")
    assert r2.cache_hit is True
    assert len(mock_client.calls) == 1

    # Different access scope misses cache
    r3 = await qa_service.answer(req1, access_scope="admin")
    assert r3.cache_hit is False
    assert len(mock_client.calls) == 2

    # Changing prompt version invalidates cache
    qa_service.settings.qa_prompt_version = "qa-v2"
    r4 = await qa_service.answer(req1, access_scope="participant")
    assert r4.cache_hit is False
    assert len(mock_client.calls) == 3


# --- 7. Benchmark Validation & Regression Tests ---


def test_benchmark_sample_file_hygiene():
    bench_path = Path(__file__).resolve().parents[2] / "data" / "qa_benchmark_sample.json"
    ids_path = Path(__file__).resolve().parents[2] / "data" / "ids.json"
    if not bench_path.is_file():
        pytest.skip("Optional local QA benchmark is not available in a source checkout")
    items = json.loads(bench_path.read_text(encoding="utf-8"))
    valid_ids = set(json.loads(ids_path.read_text(encoding="utf-8")))

    assert len(items) >= 20
    validate_benchmark(items, valid_ids)


async def test_regression_existing_routes_work_when_qa_unavailable(tmp_path):
    submissions = []
    mock_transport = httpx.ASGITransport(app=mock_dres_app)

    async def dispatch(request):
        if request.url.path == f"/api/v2/submit/{EVALUATION_ID}":
            submissions.append(json.loads(request.content))
        return await mock_transport.handle_async_request(request)

    _, engine, _, _ = _setup_test_app(tmp_path, qa_enabled=False, client_ready=False,
                                      dres_transport=httpx.MockTransport(dispatch))
    engine.image_metadata = _test_metadata_store()
    async with mock_transport, httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        h = await client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        await _login_client(client)

        s = await client.post("/api/search", json={"query": "a person in kitchen", "k": 5})
        assert s.status_code == 200
        assert len(s.json()["results"]) == 3

        m = await client.get("/api/metadata/08_1002.jpg")
        assert m.status_code == 200
        assert m.json()["time"]["clock"] == "08:16:42"
        assert m.json()["metadata"]["people_count_estimate"] == 1

        selected = s.json()["results"][-1]["id"]
        assert selected == "09_1574.jpg"
        sub = await client.post("/api/submit", json={"id": selected})
        assert sub.status_code == 200
        assert sub.json()["verdict"] == "correct"

    assert submissions == [{"answerSets": [{"answers": [{
        "mediaItemName": "day1_Kitchen_09_1574",
        "mediaItemCollectionName": "castle5000",
    }]}]}]
