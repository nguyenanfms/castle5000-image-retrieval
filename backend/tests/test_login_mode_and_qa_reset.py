import asyncio
from pathlib import Path

import httpx
import pytest

from app.config import Settings
from app.dres_client import DresClient
from app.gateway import DresGateway, GatewayError
from app.qa_reasoning import ReasoningQA
from app.sessions import SessionStore
from tools.mock_dres import EVALUATION_ID, app as mock_dres_app


class RealDresDown(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request):
        raise AssertionError("demo mode must never call the real DRES")


def make_gateway(with_demo=True):
    settings = Settings(_env_file=None, dres_base_url="http://real-dres", dres_evaluation_id=None,
                        session_secret="test-secret")
    real = DresClient(settings, transport=RealDresDown())
    demo = DresClient(settings, transport=httpx.ASGITransport(app=mock_dres_app), base_url="http://demo-dres")
    return DresGateway(settings, real, SessionStore(settings),
                       demo_client=demo if with_demo else None,
                       demo_evaluation_id=EVALUATION_ID if with_demo else None)


async def test_demo_login_uses_mock_dres_and_its_evaluation():
    gateway = make_gateway()
    assert gateway.modes == ["real", "demo"]
    cookie, session = await gateway.login("student", "student", mode="demo")
    assert session.mode == "demo" and gateway.has_evaluation(session)
    task, _ = await gateway.current_task(cookie)
    assert task is not None
    assert (await gateway.submit(cookie, "08_1002.jpg"))[0] == "correct"


async def test_demo_mode_is_refused_when_disabled():
    gateway = make_gateway(with_demo=False)
    with pytest.raises(GatewayError) as exc:
        await gateway.login("student", "student", mode="demo")
    assert exc.value.code == "mode_unavailable"


class Service:
    class settings:
        qa_sequence_path = Path("missing-sequences.json")
        qa_people_catalog_path = Path("missing-people.json")
        qa_cache_size = 8
        qa_cache_ttl_s = 60


def make_reasoner(monkeypatch, started):
    reasoner = ReasoningQA(Service())

    async def slow_answer(req, owner, rid, deadline, versions):
        reasoner.stage(owner, req.conversation_id, "retrieving", rid)
        reasoner._progress(owner, req.conversation_id, rid)["image_ids"] = [rid]
        started.set()
        await asyncio.sleep(30)

    monkeypatch.setattr(reasoner, "_answer", slow_answer)
    return reasoner


class Req:
    def __init__(self, cid):
        self.conversation_id = cid

    def model_copy(self, update):
        return Req(update["conversation_id"])


async def test_new_question_cancels_previous_and_old_one_cannot_write_progress(monkeypatch):
    started = asyncio.Event()
    reasoner = make_reasoner(monkeypatch, started)
    first = asyncio.create_task(reasoner.answer(Req("c1"), "u", "r1", 0, None))
    await started.wait()
    started.clear()
    second = asyncio.create_task(reasoner.answer(Req("c1"), "u", "r2", 0, None))
    await started.wait()
    with pytest.raises(asyncio.CancelledError):
        await first
    # A stale request must not overwrite the images shown for the new question.
    reasoner.stage("u", "c1", "observing", "r1")
    reasoner._progress("u", "c1", "r1")["image_ids"] = ["stale"]
    assert reasoner.progress["u", "c1"]["image_ids"] == ["r2"]
    second.cancel()


async def test_reset_cancels_and_forgets_conversation(monkeypatch):
    started = asyncio.Event()
    reasoner = make_reasoner(monkeypatch, started)
    reasoner.conversations["u", "c1"] = (1e18, [{"image_ids": ["a.jpg"]}])
    reasoner.conversations["other", "c1"] = (1e18, [])
    running = asyncio.create_task(reasoner.answer(Req("c1"), "u", "r1", 0, None))
    await started.wait()
    assert reasoner.reset("u", "c1", clear=True) == 1
    with pytest.raises(asyncio.CancelledError):
        await running
    assert ("u", "c1") not in reasoner.conversations and ("u", "c1") not in reasoner.progress
    assert ("other", "c1") in reasoner.conversations
