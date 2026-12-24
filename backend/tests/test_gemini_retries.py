import asyncio
import json
import time

import httpx
import pytest

from app.qa_client import GeminiQAClient, QAClientError, QAInvalidOutputError, QATimeoutError, QAUnavailableError
from app.qa_evidence import EvidenceInput


@pytest.mark.parametrize('statuses,expected,calls', [
    ([503, 200], 'success', 2),
    ([503, 503, 503], 'unavailable', 3),
    ([403], 'auth', 1),
])
async def test_gemini_transient_responses_only(statuses, expected, calls, monkeypatch):
    delays, requests = [], []

    async def fake_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr('app.qa_client.asyncio.sleep', fake_sleep)
    monkeypatch.setattr('app.qa_client.random.uniform', lambda *args: 0)

    def handler(request):
        requests.append(request)
        status = statuses[len(requests)-1]
        if status != 200:
            return httpx.Response(status, json={'error': {'status': 'UNAVAILABLE'}})
        answer = {'context_match': 'yes', 'answerability': 'answerable', 'answer': 'A cup', 'evidence_ids': ['e1']}
        return httpx.Response(200, json={'candidates': [{'content': {'parts': [{'text': json.dumps(answer)}]}}]})

    client = GeminiQAClient('test-key', 'test-model', transport=httpx.MockTransport(handler))
    evidence = [EvidenceInput(evidence_id='e1', image_id='test.jpg', image_bytes=b'fake')]
    try:
        if expected == 'success':
            assert (await client.answer('What is visible?', 'en', evidence, time.monotonic()+20)).answer == 'A cup'
        else:
            error = QAUnavailableError if expected == 'unavailable' else QAClientError
            with pytest.raises(error):
                await client.answer('What is visible?', 'en', evidence, time.monotonic()+20)
        assert len(requests) == calls
        assert delays == [1, 2][:calls-1]
        assert all(r.content == requests[0].content for r in requests)
    finally:
        await client.aclose()


async def test_gemini_retry_respects_deadline_and_cancellation(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(503)

    client = GeminiQAClient('test-key', 'test-model', transport=httpx.MockTransport(handler))
    try:
        assert (await client._generate({}, time.monotonic()+0.5)).status_code == 503
        assert len(requests) == 1

        async def cancelled_sleep(delay):
            raise asyncio.CancelledError()

        monkeypatch.setattr('app.qa_client.asyncio.sleep', cancelled_sleep)
        with pytest.raises(asyncio.CancelledError):
            await client._generate({}, time.monotonic()+20)
        assert len(requests) == 2
    finally:
        await client.aclose()


async def test_gemini_connection_error_does_not_leak_key_or_retry():
    requests = []

    def handler(request):
        requests.append(request)
        raise httpx.ConnectError(str(request.url), request=request)

    client = GeminiQAClient('private-test-key', 'test-model', transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(QAUnavailableError) as error:
            await client._generate({}, time.monotonic()+20)
        assert 'private-test-key' not in error.value.message
        assert len(requests) == 1
    finally:
        await client.aclose()


@pytest.mark.parametrize('status,code', [(429, 'qa_provider_rate_limited'), (403, 'qa_provider_auth'), (404, 'qa_provider_model')])
async def test_gemini_upstream_errors_are_not_json_errors(status, code):
    client = GeminiQAClient('test', 'model', transport=httpx.MockTransport(lambda req: httpx.Response(status)))
    try:
        with pytest.raises(QAClientError) as error:
            await client.answer('test', 'en', [], time.monotonic()+5)
        assert error.value.code == code
    finally:
        await client.aclose()


async def test_gemini_reads_all_final_text_parts_and_skips_thoughts():
    text = json.dumps({'context_match': 'yes', 'answerability': 'answerable', 'answer': 'Red', 'evidence_ids': ['e1']})
    parts = [{'text': 'internal reasoning', 'thought': True}, {'text': text[:20]}, {'text': text[20:]}]
    client = GeminiQAClient('test', 'model', transport=httpx.MockTransport(lambda req: httpx.Response(200, json={'candidates': [{'finishReason': 'STOP', 'content': {'parts': parts}}]})))
    try:
        out = await client.answer('test', 'en', [], time.monotonic()+5)
        assert out.answer == 'Red'
    finally:
        await client.aclose()


async def test_gemini_reports_truncated_output():
    client = GeminiQAClient('test', 'model', transport=httpx.MockTransport(lambda req: httpx.Response(200, json={'candidates': [{'finishReason': 'MAX_TOKENS', 'content': {'parts': [{'text': '{'}]}}]})))
    try:
        with pytest.raises(QAInvalidOutputError, match='MAX_TOKENS'):
            await client.answer('test', 'en', [], time.monotonic()+5)
    finally:
        await client.aclose()


async def test_gemini_enforces_wall_clock_deadline():
    async def stalled_handler(req):
        await asyncio.Future()
    client = GeminiQAClient('test', 'model', transport=httpx.MockTransport(stalled_handler))
    try:
        started = time.monotonic()
        with pytest.raises(QATimeoutError):
            await client._generate({}, time.monotonic()+0.03)
        assert time.monotonic()-started < 1
    finally:
        await client.aclose()


async def test_backup_key_used_after_quota_and_remembered(monkeypatch):
    async def fake_sleep(delay):
        pass
    monkeypatch.setattr('app.qa_client.asyncio.sleep', fake_sleep)
    keys = []

    def handler(request):
        key = request.url.params['key']
        keys.append(key)
        if key == 'primary':
            return httpx.Response(429, json={'error': {'status': 'RESOURCE_EXHAUSTED'}})
        answer = {'context_match': 'yes', 'answerability': 'answerable', 'answer': 'A cup', 'evidence_ids': ['e1']}
        return httpx.Response(200, json={'candidates': [{'content': {'parts': [{'text': json.dumps(answer)}]}}]})

    client = GeminiQAClient('primary', 'test-model', backup_api_key='backup', transport=httpx.MockTransport(handler))
    evidence = [EvidenceInput(evidence_id='e1', image_id='test.jpg', image_bytes=b'fake')]
    try:
        assert (await client.answer('What is visible?', 'en', evidence, time.monotonic()+20)).answer == 'A cup'
        assert keys == ['primary', 'backup']
        # The exhausted key cools down: the next call goes straight to the backup.
        await client.answer('What is visible?', 'en', evidence, time.monotonic()+20)
        assert keys == ['primary', 'backup', 'backup']
    finally:
        await client.aclose()


async def test_several_backup_keys_tried_in_order(monkeypatch):
    async def fake_sleep(delay):
        pass
    monkeypatch.setattr('app.qa_client.asyncio.sleep', fake_sleep)
    keys = []

    def handler(request):
        key = request.url.params['key']
        keys.append(key)
        if key in ('primary', 'backup1'):
            return httpx.Response(429, json={'error': {'status': 'RESOURCE_EXHAUSTED'}})
        answer = {'context_match': 'yes', 'answerability': 'answerable', 'answer': 'A cup', 'evidence_ids': ['e1']}
        return httpx.Response(200, json={'candidates': [{'content': {'parts': [{'text': json.dumps(answer)}]}}]})

    client = GeminiQAClient('primary', 'test-model', backup_api_key=['backup1', 'backup2', ''],
                            transport=httpx.MockTransport(handler))
    evidence = [EvidenceInput(evidence_id='e1', image_id='test.jpg', image_bytes=b'fake')]
    try:
        assert (await client.answer('What is visible?', 'en', evidence, time.monotonic()+20)).answer == 'A cup'
        assert keys == ['primary', 'backup1', 'backup2']
        # Both exhausted keys cool down: the next call goes straight to the third key.
        await client.answer('What is visible?', 'en', evidence, time.monotonic()+20)
        assert keys == ['primary', 'backup1', 'backup2', 'backup2']
    finally:
        await client.aclose()


def test_settings_read_gemini_key_array(tmp_path):
    from app.config import Settings
    env = tmp_path / '.env'
    env.write_text('QA_PROVIDER=gemini\nGEMINI_API_KEYS=["k1", " k2 ", "", "k1"]\n', encoding='utf-8')
    settings = Settings(_env_file=env)
    assert settings.gemini_keys == ['k1', 'k2']
    assert settings.qa_api_key == 'k1'  # gemini QA uses the first key when QA_API_KEY is empty
    assert Settings(_env_file=None, gemini_api_keys='k1,k2').gemini_keys == ['k1', 'k2']
    assert Settings(_env_file=None, gemini_api_keys='').gemini_keys == []
    # Gemini keys never go to another provider's server.
    assert Settings(_env_file=None, qa_provider='openai_compatible', gemini_api_keys=['k1']).qa_api_key == ''


async def test_without_backup_key_quota_error_is_reported():
    def handler(request):
        return httpx.Response(429, json={'error': {'status': 'RESOURCE_EXHAUSTED'}})

    client = GeminiQAClient('primary', 'test-model', transport=httpx.MockTransport(handler))
    evidence = [EvidenceInput(evidence_id='e1', image_id='test.jpg', image_bytes=b'fake')]
    try:
        with pytest.raises(QAClientError) as error:
            await client.answer('What is visible?', 'en', evidence, time.monotonic()+20)
        assert error.value.status == 429
    finally:
        await client.aclose()


async def test_overload_moves_to_the_next_key_at_once(monkeypatch):
    # 503 strikes single requests at random: with keys left, try the next key instead of waiting on this one.
    delays, keys = [], []

    async def fake_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr('app.qa_client.asyncio.sleep', fake_sleep)

    def handler(request):
        keys.append(request.url.params['key'])
        if request.url.params['key'] != 'k3':
            return httpx.Response(503, json={'error': {'status': 'UNAVAILABLE'}})
        answer = {'context_match': 'yes', 'answerability': 'answerable', 'answer': 'A cup', 'evidence_ids': ['e1']}
        return httpx.Response(200, json={'candidates': [{'content': {'parts': [{'text': json.dumps(answer)}]}}]})

    client = GeminiQAClient('k1', 'test-model', backup_api_key=['k2', 'k3'], transport=httpx.MockTransport(handler))
    evidence = [EvidenceInput(evidence_id='e1', image_id='test.jpg', image_bytes=b'fake')]
    try:
        assert (await client.answer('What is visible?', 'en', evidence, time.monotonic()+20)).answer == 'A cup'
    finally:
        await client.aclose()
    assert keys == ['k1', 'k2', 'k3'] and delays == []
