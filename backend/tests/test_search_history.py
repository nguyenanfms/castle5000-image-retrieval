import csv
import json
from urllib.parse import quote

import httpx
from fastapi import FastAPI, HTTPException

from backend.app.schemas import QARequest, QAResponse, SearchRequest, SearchResponse
from backend.app.search_history import append_event, history_page, read_events, save_relevance
from backend.app.search_history_report import main as report
from backend.app.search_history_route import SearchHistoryRoute


async def test_ranked_api_results_can_be_evaluated_offline(monkeypatch, tmp_path):
    db = tmp_path / "history.sqlite3"
    monkeypatch.setenv("SEARCH_HISTORY_DB", str(db))
    app = FastAPI()
    app.router.route_class = SearchHistoryRoute

    @app.post("/api/search", response_model=SearchResponse)
    async def search(req: SearchRequest):
        if req.query == "denied":
            raise HTTPException(status_code=401)
        results = [
            {"id": "02_001.jpg", "score": 0.4, "thumb": "/thumbs/02_001.jpg"},
            {"id": "01_002.jpg", "score": 0.8, "thumb": "/thumbs/01_002.jpg"},
        ] if req.query == "open fridge" else []
        return SearchResponse(results=results, took_ms=10, mode="clip", detail_queries=["fridge"])

    @app.post("/api/qa", response_model=QAResponse)
    async def qa(req: QARequest):
        scope = {"retrieved_image_ids": ["01_002.jpg", "02_001.jpg"]} if req.mode == "auto" else {}
        return QAResponse(
            request_id="qa-test", status="answered", answer="Hai người", took_ms=12,
            examined_scope=scope, evidence=[{"image_id": "02_001.jpg"}],
            versions={"model": "test", "prompt": "test", "corpus": "test"},
        )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/search", json={"query": "open fridge", "k": 5},
            headers={"X-Search-Original-Query": quote("Mở tủ lạnh")},
        )
        assert response.status_code == 200
        assert (await client.post("/api/search", json={"query": "no match"})).json()["results"] == []
        assert (await client.post("/api/search", json={"query": "denied"})).status_code == 401
        assert (await client.post("/api/qa", json={"question": "Có mấy người?"})).status_code == 200
        assert (await client.post("/api/qa", json={
            "question": "Có mấy người?", "mode": "selected_image", "image_id": "02_001.jpg",
        })).status_code == 200

    events = read_events(db)
    assert list(events) == [1, 2, 3, 4]
    assert events[1]["original_query"] == "Mở tủ lạnh"
    assert events[1]["ranking"] == [
        {"rank": 1, "image_id": "02_001.jpg", "score": 0.4},
        {"rank": 2, "image_id": "01_002.jpg", "score": 0.8},
    ]
    assert events[3]["answer"] == "Hai người"
    assert events[3]["evidence_ids"] == ["02_001.jpg"]

    runs = tmp_path / "runs.csv"
    report(["--output", str(runs)])
    with runs.open(encoding="utf-8-sig", newline="") as file:
        first = next(csv.DictReader(file))
    assert first["original_query"] == "Mở tủ lạnh"
    assert json.loads(first["image_ids"]) == ["02_001.jpg", "01_002.jpg"]

    answers = tmp_path / "answers.csv"
    answers.write_text(
        "history_id,image_id\n1,01_002\n1,999.jpg\n2,01_002.jpg\n3,01_002.JPG\n4,02_001.jpg\n",
        encoding="utf-8-sig",
    )
    output = tmp_path / "evaluation.csv"
    report(["--answers", str(answers), "--output", str(output)])
    with output.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["rank"] for row in rows] == ["2", "", "", "1", ""]
    assert [row["match_status"] for row in rows] == [
        "found", "not_found", "not_found", "found", "no_ranking",
    ]
    assert [row["hit_at_1"] for row in rows] == ["0", "0", "0", "1", ""]
    assert [row["hit_at_5"] for row in rows] == ["1", "0", "0", "1", ""]


async def test_unwritable_history_leaves_search_response_usable(monkeypatch, tmp_path, caplog):
    invalid_parent = tmp_path / "file"
    invalid_parent.touch()
    monkeypatch.setenv("SEARCH_HISTORY_DB", str(invalid_parent / "history.sqlite3"))
    app = FastAPI()
    app.router.route_class = SearchHistoryRoute

    @app.post("/api/search")
    async def search(req: SearchRequest):
        return {"results": [{"id": "02_001.jpg"}]}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/search", json={"query": "secret test query"})

    assert response.status_code == 200
    assert response.json() == {"results": [{"id": "02_001.jpg"}]}
    assert "Search history write failed" in caplog.text
    assert "secret test query" not in caplog.text
def test_relevance_updates_metrics_without_counting_an_attempt_twice(tmp_path):
    path = tmp_path / "history.sqlite3"
    for _ in range(2):
        append_event(path, "today", "/api/search", {
            "owner": "alice", "ranking": [{"rank": 1, "image_id": "08_1.jpg"},
                                           {"rank": 2, "image_id": "08_2.jpg"}],
        })
    assert save_relevance(path, "bob", 1, ["08_1"]) is None
    assert save_relevance(path, "alice", 1, ["day1_Kitchen_08_2"])["metrics"]["rank"] == 2
    summary = save_relevance(path, "alice", 2, ["missing"])["summary"]
    assert summary == {"count": 2, "mrr": .25, "hit1": 0, "hit5": .5, "hit10": .5}
    save_relevance(path, "alice", 1, ["08_1.jpg"])
    page = history_page(path, "alice", None)
    assert page["summary"]["count"] == 2 and page["summary"]["mrr"] == .5
    assert page["events"][1]["expected_ids"] == ["08_1.jpg"]
    assert save_relevance(path, "alice", 2, [])["summary"]["mrr"] == 1


def test_history_page_separates_kis_and_qa_with_counts(tmp_path):
    path = tmp_path / "history.sqlite3"
    append_event(path, "t1", "/api/search", {"owner": "u1", "query": "open fridge", "ranking": [{"rank": 1, "image_id": "08_1.jpg"}]})
    append_event(path, "t2", "/api/qa", {"owner": "u1", "query": "how many people", "answer": "5 người", "evidence_ids": ["08_1.jpg"]})
    append_event(path, "t3", "/api/search", {"owner": "u1", "query": "blue shirt", "ranking": []})
    all_page = history_page(path, "u1", None)
    assert all_page["counts"] == {"total": 3, "kis": 2, "qa": 1}
    assert len(all_page["events"]) == 3
    kis_page = history_page(path, "u1", None, kind="kis")
    assert len(kis_page["events"]) == 2 and all(e["endpoint"] == "/api/search" for e in kis_page["events"])
    qa_page = history_page(path, "u1", None, kind="qa")
    assert len(qa_page["events"]) == 1 and qa_page["events"][0]["answer"] == "5 người"


def test_prune_history_keeps_recent_and_graded_events(tmp_path):
    import sqlite3
    from datetime import datetime, timezone
    from app.search_history import append_event, prune_history
    db = tmp_path / "h.sqlite3"
    for stamp in ("2026-11-20T10:00:00.000+00:00", "2026-11-21T10:00:00.000+00:00", "2026-11-29T10:00:00.000+00:00"):
        append_event(db, stamp, "/api/search", {"owner": "o", "ranking": []})
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE relevance (event_id INTEGER PRIMARY KEY, owner TEXT, labels TEXT, rr REAL, "
                  "hit1 INTEGER, hit5 INTEGER, hit10 INTEGER)")
        c.execute("INSERT INTO relevance VALUES (2, 'o', '[]', 1, 1, 1, 1)")  # the 21 Nov search was graded
    assert prune_history(db, 7, datetime(2026, 11, 30, tzinfo=timezone.utc)) == 1
    with sqlite3.connect(db) as c:
        assert [r[0] for r in c.execute("SELECT id FROM search_events ORDER BY id")] == [2, 3]
    assert prune_history(db, 0) == 0 and prune_history(tmp_path / "missing.sqlite3", 7) == 0
