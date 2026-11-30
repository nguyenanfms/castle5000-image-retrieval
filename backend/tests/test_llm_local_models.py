import asyncio
from types import SimpleNamespace

import httpx

from app import llm_runtime


def _run(monkeypatch, handler):
    real = httpx.AsyncClient
    monkeypatch.setattr(llm_runtime.httpx, 'AsyncClient',
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    settings = SimpleNamespace(qa_ollama_base_url='http://127.0.0.1:11434/v1')
    return asyncio.run(llm_runtime.find_local_models(settings))


def test_lists_ollama_models_vision_first(monkeypatch):
    def handler(request):
        if request.url.path == '/api/tags':
            return httpx.Response(200, json={'models': [{'name': 'llama3:8b'}, {'name': 'qwen2.5vl:7b'}]})
        caps = ['completion', 'vision'] if b'qwen' in request.content else ['completion']
        return httpx.Response(200, json={'capabilities': caps})
    out = _run(monkeypatch, handler)
    assert out['ollama'] is True
    assert [(m['model'], m['vision']) for m in out['models']] == [('qwen2.5vl:7b', True), ('llama3:8b', False)]
    assert out['models'][0]['base_url'] == 'http://127.0.0.1:11434/v1'


def test_no_ollama_running(monkeypatch):
    monkeypatch.delenv('OLLAMA_HOST', raising=False)
    def handler(request):
        raise httpx.ConnectError('refused', request=request)
    out = _run(monkeypatch, handler)
    assert out == {'ollama': False, 'base_url': 'http://127.0.0.1:11434/v1', 'models': []}


def test_finds_ollama_moved_with_ollama_host(monkeypatch):
    monkeypatch.setenv('OLLAMA_HOST', '0.0.0.0:11500')
    def handler(request):
        if request.url.port != 11500:
            raise httpx.ConnectError('refused', request=request)
        if request.url.path == '/api/tags':
            return httpx.Response(200, json={'models': [{'name': 'llava:7b'}]})
        return httpx.Response(200, json={'capabilities': ['vision']})
    out = _run(monkeypatch, handler)
    assert out['ollama'] is True and out['base_url'] == 'http://127.0.0.1:11500/v1'
    assert out['models'][0]['model'] == 'llava:7b' and out['models'][0]['base_url'] == 'http://127.0.0.1:11500/v1'
