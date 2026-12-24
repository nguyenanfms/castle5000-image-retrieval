import httpx
import pytest

from app.config import Settings
from app.dres_client import DresAuthError, DresClient
from tools.mock_dres import EVALUATION_ID, SESSION_ID, app as mock_dres_app


@pytest.fixture
def client() -> DresClient:
    transport = httpx.ASGITransport(app=mock_dres_app)
    settings = Settings(dres_base_url="http://mock-dres")
    return DresClient(settings, transport=transport)


async def test_login_success(client: DresClient):
    user = await client.login("student", "student")
    assert user.session_id == SESSION_ID
    assert user.username == "student"


async def test_login_failure_raises_auth_error(client: DresClient):
    with pytest.raises(DresAuthError):
        await client.login("student", "wrong-password")


async def test_current_task_running(client: DresClient):
    task = await client.current_task(EVALUATION_ID, SESSION_ID)
    assert task is not None
    assert task.name == "Task 1"
    assert task.duration_s == 300


async def test_current_task_unknown_evaluation_returns_none(client: DresClient):
    task = await client.current_task("no-such-eval", SESSION_ID)
    assert task is None


async def test_current_task_bad_session_raises_auth_error(client: DresClient):
    with pytest.raises(DresAuthError):
        await client.current_task(EVALUATION_ID, "bad-session")


async def test_submit_correct(client: DresClient):
    verdict, _ = await client.submit(EVALUATION_ID, SESSION_ID, "any-id.jpg")
    assert verdict == "correct"


async def test_submit_text_uses_only_text_and_preserves_unicode():
    import json
    import httpx
    from app.config import Settings

    calls = []
    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(202, json={"submission": "INDETERMINATE"})

    client = DresClient(Settings(dres_base_url="http://mock"), transport=httpx.MockTransport(handler))
    try:
        verdict, _ = await client.submit_text("eval", "session", "màu đỏ")
        assert verdict == "submitted"
        assert calls == [{"answerSets": [{"answers": [{"text": "màu đỏ"}]}]}]
    finally:
        await client.aclose()


async def test_submit_wrong(client: DresClient):
    verdict, _ = await client.submit(EVALUATION_ID, SESSION_ID, "wrong-id")
    assert verdict == "wrong"


async def test_submit_pending_202(client: DresClient):
    verdict, _ = await client.submit(EVALUATION_ID, SESSION_ID, "trigger-202")
    assert verdict == "pending"


async def test_submit_not_found_404(client: DresClient):
    verdict, message = await client.submit(EVALUATION_ID, SESSION_ID, "trigger-404")
    assert verdict == "error"
    assert message


async def test_submit_rejected_412(client: DresClient):
    verdict, message = await client.submit(EVALUATION_ID, SESSION_ID, "trigger-412")
    assert verdict == "rejected"
    assert message


async def test_submit_bad_session_raises_auth_error(client: DresClient):
    with pytest.raises(DresAuthError):
        await client.submit(EVALUATION_ID, "bad-session", "any-id.jpg")


async def test_server_time(client: DresClient):
    ts = await client.server_time()
    assert ts > 0


async def test_submit_text_never_reports_a_verdict():
    """QA is graded by hand: even a CORRECT/WRONG placeholder from DRES is shown only as submitted."""
    import httpx
    from app.config import Settings

    for status, body in ((200, {"submission": "CORRECT"}), (200, {"submission": "WRONG"}), (202, {})):
        client = DresClient(Settings(dres_base_url="http://mock"),
                            transport=httpx.MockTransport(lambda r, s=status, b=body: httpx.Response(s, json=b)))
        try:
            verdict, _ = await client.submit_text("eval", "session", "3")
            assert verdict == "submitted"
        finally:
            await client.aclose()


async def test_submit_text_keeps_rejections():
    import httpx
    from app.config import Settings

    client = DresClient(Settings(dres_base_url="http://mock"),
                        transport=httpx.MockTransport(lambda r: httpx.Response(412, json={"description": "closed"})))
    try:
        verdict, message = await client.submit_text("eval", "session", "3")
        assert verdict == "rejected" and "closed" in message
    finally:
        await client.aclose()


def test_qa_task_type_names():
    from app.dres_client import is_qa_task
    for name in ("LSC Question & Answer Text", "QA", "Q&A", "lsc-qa", "Question"):
        assert is_qa_task(name), name
    for name in ("visual", "KIS", "Known-Item Search", "", None, "quality"):
        assert not is_qa_task(name), name


async def test_refusals_explained_as_in_the_dres_guide():
    """Section 7.3 of DRES_HuongDan_Castle5000.pdf: what each refusal means for the team."""
    import httpx
    from app.config import Settings

    cases = [
        (400, "Run manager is in wrong state and cannot accept any more submission.", "rejected", "Không có task"),
        (400, "Could not find media item 10_1528.", "error", "Sai tên ảnh"),
        (500, "Could not find media item x", "error", "Sai tên ảnh"),
        (404, "Evaluation abc could not be found.", "error", "Sai Evaluation ID"),
        (412, "Submission rejected by filter.", "rejected", "đã nộp"),
    ]
    for status, description, verdict, phrase in cases:
        client = DresClient(Settings(dres_base_url="http://mock"), transport=httpx.MockTransport(
            lambda r, s=status, d=description: httpx.Response(s, json={"status": False, "description": d})))
        try:
            got, message = await client.submit("eval", "session", "day1_Kitchen_10_1528", "castle5000")
            assert got == verdict and phrase in message and description in message, (status, got, message)
        finally:
            await client.aclose()
