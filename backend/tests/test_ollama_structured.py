import json
import time

import httpx

from app.qa_client import OpenAICompatibleQAClient, create_qa_client
from app.config import Settings
from app.qa_evidence import EvidenceInput


def run_inline(coro):
    try:
        coro.send(None)
    except StopIteration as done:
        return done.value
    raise AssertionError('unexpected asynchronous suspension')


class Timeout:
    async def __aenter__(self):
        pass

    async def __aexit__(self, *args):
        pass


def test_openai_compatible_structured_reasoning_with_image(monkeypatch):
    monkeypatch.setattr('app.qa_client.asyncio.timeout', lambda seconds: Timeout())
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={'choices': [{'message': {'content': '{"observations": []}'}}]})

    async def run():
        client = OpenAICompatibleQAClient('http://localhost:11434/v1', '', 'vision-model',
                                          transport=httpx.MockTransport(handler))
        try:
            evidence = [EvidenceInput(evidence_id='e1', image_id='a.jpg', image_bytes=b'image')]
            result = await client.structured('Inspect the image', evidence, time.monotonic() + 5)
            assert result == {'observations': []}
        finally:
            await client.aclose()

    run_inline(run())
    assert requests[0].url.path == '/v1/chat/completions'
    payload = json.loads(requests[0].content)
    content = payload['messages'][0]['content']
    assert 'a.jpg' in content[1]['text']
    assert content[2]['image_url']['url'].startswith('data:image/')
    assert payload['response_format'] == {'type': 'json_object'}


def test_provider_selection_keeps_local_and_gemini_settings_separate():
    settings = Settings(_env_file=None, qa_provider='ollama', qa_model='gemini-example',
                        qa_api_key='example', qa_ollama_model='local-vision')
    client = create_qa_client(settings)
    assert client.model_version == 'local-vision'
    assert client._base_url == 'http://127.0.0.1:11434/v1'
    assert client._api_key == ''
    settings.qa_provider = 'gemini'
    client = create_qa_client(settings)
    assert client.model_version == 'gemini-example'
