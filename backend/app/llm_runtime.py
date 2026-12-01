"""Runtime configuration and live initialization probe for KIS and QA LLM providers."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
from fastapi import HTTPException

from .qa_client import GeminiQAClient, OpenAICompatibleQAClient, QAClientError
from .search_plan import SearchPlanError, SearchPlanner

VALID_PROVIDERS = {"gemini", "ollama", "openai_compatible"}
DEFAULT_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/v1"


def llm_config_path(settings) -> Path:
    return Path(settings.ids_path).parent / "llm-ui-config.json"


def _clean_provider(value: str | None, fallback: str = "gemini") -> str:
    p = (value or fallback or "gemini").strip().lower()
    if p not in VALID_PROVIDERS:
        raise HTTPException(422, f"Provider không hợp lệ: {value}")
    return p


def _validate_url(url: str | None) -> str:
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise HTTPException(422, "Base URL phải bắt đầu bằng http:// hoặc https://")
    return cleaned


def _default_base_url(provider: str, settings) -> str:
    if provider == "gemini":
        return (getattr(settings, "qa_base_url", "") or DEFAULT_GEMINI_URL).strip().rstrip("/")
    if provider == "ollama":
        return (getattr(settings, "qa_ollama_base_url", "") or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    return (getattr(settings, "qa_base_url", "") or "").strip().rstrip("/")


def _default_model(target: str, provider: str, settings) -> str:
    if provider == "ollama":
        return (getattr(settings, "qa_ollama_model", "") or "qwen2.5vl:7b").strip()
    if target == "kis":
        return (getattr(settings, "search_plan_model", "") or "gemini-3.5-flash-lite").strip()
    return (getattr(settings, "qa_model", "") or "gemini-3.5-flash-lite").strip()


def _build_qa_client(settings, provider: str, model: str, base_url: str, api_key: str):
    if provider == "gemini":
        primary = api_key or settings.qa_api_key
        return GeminiQAClient(
            api_key=primary,
            model=model,
            base_url=base_url or DEFAULT_GEMINI_URL,
            max_output_tokens=settings.qa_max_output_tokens,
            backup_api_key=settings.gemini_keys,
        )
    return OpenAICompatibleQAClient(
        base_url=base_url or (settings.qa_ollama_base_url if provider == "ollama" else settings.qa_base_url),
        api_key=api_key or ("" if provider == "ollama" else settings.qa_api_key),
        model=model,
        max_output_tokens=settings.qa_max_output_tokens,
    )


def _view_from_app(app, settings) -> dict:
    planner = getattr(app.state, "search_planner", None)
    qa_service = getattr(app.state, "qa_service", None)
    qa_client = getattr(qa_service, "client", None) if qa_service else None

    kis_provider = getattr(planner, "provider", "gemini") if planner else "gemini"
    kis_model = getattr(planner, "model", settings.search_plan_model) if planner else settings.search_plan_model
    kis_base = getattr(planner, "base_url", DEFAULT_GEMINI_URL) if planner else DEFAULT_GEMINI_URL
    kis_keys = list(getattr(planner, "keys", [])) if planner else []
    kis_ready = bool(kis_model and (kis_keys if kis_provider == "gemini" else kis_base))

    if isinstance(qa_client, GeminiQAClient):
        qa_provider = "gemini"
        qa_model = qa_client._model
        qa_base = qa_client._base_url
        qa_keys = list(qa_client._api_keys)
    elif isinstance(qa_client, OpenAICompatibleQAClient):
        qa_base = qa_client._base_url
        qa_provider = "ollama" if "11434" in qa_base or getattr(app.state, "qa_ui_provider", "") == "ollama" else "openai_compatible"
        qa_model = qa_client._model
        qa_keys = [qa_client._api_key] if qa_client._api_key else []
    else:
        qa_provider = _clean_provider(settings.qa_provider, "gemini")
        qa_model = _default_model("qa", qa_provider, settings)
        qa_base = _default_base_url(qa_provider, settings)
        qa_keys = [k for k in dict.fromkeys([settings.qa_api_key, *settings.gemini_keys]) if k] if qa_provider == "gemini" else []

    return {
        "kis": {
            "provider": kis_provider,
            "model": kis_model,
            "base_url": kis_base,
            "has_api_key": bool(kis_keys),
            "key_count": len(kis_keys),
            "ready": kis_ready,
        },
        "qa": {
            "provider": qa_provider,
            "model": qa_model,
            "base_url": qa_base,
            "has_api_key": bool(qa_keys),
            "key_count": len(qa_keys),
            "ready": bool(qa_client.is_ready()) if qa_client else False,
        },
    }


def get_llm_config_view(app, settings) -> dict:
    return _view_from_app(app, settings)


def _ollama_bases(settings) -> list[str]:
    """Where Ollama may listen: the configured URL, OLLAMA_HOST (how Ollama itself is moved), the default."""
    bases = [_default_base_url("ollama", settings)]
    host = os.environ.get("OLLAMA_HOST", "").strip()
    if host:
        host = host if "://" in host else f"http://{host}"
        parsed = urlparse(host)
        if parsed.hostname:
            name = "127.0.0.1" if parsed.hostname in {"0.0.0.0", "::"} else parsed.hostname
            bases.append(f"{parsed.scheme}://{name}:{parsed.port or 11434}/v1")
    bases.append(DEFAULT_OLLAMA_URL)
    return list(dict.fromkeys(b.rstrip("/") for b in bases))


async def find_local_models(settings) -> dict:
    """Models served by the local Ollama (first address that answers), vision-capable first (QA reads images)."""
    bases = _ollama_bases(settings)
    async with httpx.AsyncClient(timeout=3.0) as client:
        for base in bases:
            root = base.removesuffix("/v1")
            try:
                tags = (await client.get(f"{root}/api/tags")).json().get("models") or []
            except (httpx.HTTPError, ValueError, AttributeError):
                continue
            models = []
            for item in tags:
                name = item.get("name") or item.get("model")
                if not name:
                    continue
                try:
                    caps = (await client.post(f"{root}/api/show", json={"model": name})).json().get("capabilities") or []
                except (httpx.HTTPError, ValueError):
                    caps = []
                models.append({"provider": "ollama", "model": name, "base_url": base, "vision": "vision" in caps})
            return {"ollama": True, "base_url": base, "models": sorted(models, key=lambda m: not m["vision"])}
    return {"ollama": False, "base_url": bases[0], "models": []}


def load_saved_llm_config(settings) -> dict:
    path = llm_config_path(settings)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_llm_config(settings, view: dict) -> None:
    path = llm_config_path(settings)
    payload = {
        "kis": {k: view["kis"][k] for k in ("provider", "model", "base_url")},
        "qa": {k: view["qa"][k] for k in ("provider", "model", "base_url")},
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


async def apply_llm_config(app, settings, payload: dict, *, persist: bool = True) -> dict:
    kis_cfg = payload.get("kis") if isinstance(payload, dict) else None
    qa_cfg = payload.get("qa") if isinstance(payload, dict) else None

    if isinstance(kis_cfg, dict):
        provider = _clean_provider(kis_cfg.get("provider"), "gemini")
        model = (kis_cfg.get("model") or "").strip() or _default_model("kis", provider, settings)
        base_url = _validate_url(kis_cfg.get("base_url")) or _default_base_url(provider, settings)
        api_key = (kis_cfg.get("api_key") or "").strip()
        old_planner = getattr(app.state, "search_planner", None)
        plan_store = getattr(old_planner, "plan_store", None)
        new_planner = SearchPlanner(
            settings,
            plan_store=plan_store,
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
        )
        app.state.search_planner = new_planner
        qa_service = getattr(app.state, "qa_service", None)
        if qa_service is not None and getattr(qa_service, "kis", None) is not None:
            qa_service.kis.planner = new_planner
        verifier = getattr(app.state, "search_verifier", None)
        if verifier is not None:
            old_override = getattr(verifier, "client_override", None)
            if provider == "gemini" and not api_key and model == settings.qa_model and base_url == _default_base_url("gemini", settings):
                verifier.client_override = None
            else:
                verifier.client_override = _build_qa_client(settings, provider, model, base_url, api_key)
            verifier.cache.clear()
            if old_override is not None and hasattr(old_override, "aclose"):
                await old_override.aclose()
        if old_planner is not None:
            await old_planner.aclose()

    if isinstance(qa_cfg, dict):
        provider = _clean_provider(qa_cfg.get("provider"), "gemini")
        model = (qa_cfg.get("model") or "").strip() or _default_model("qa", provider, settings)
        base_url = _validate_url(qa_cfg.get("base_url")) or _default_base_url(provider, settings)
        api_key = (qa_cfg.get("api_key") or "").strip()
        app.state.qa_ui_provider = provider
        qa_service = getattr(app.state, "qa_service", None)
        if qa_service is not None:
            old_client = qa_service.client
            new_client = _build_qa_client(settings, provider, model, base_url, api_key)
            qa_service.client = new_client
            if hasattr(qa_service, "_cache"):
                qa_service._cache.clear()
            if getattr(qa_service, "reasoning", None) is not None:
                qa_service.reasoning.evidence_store.clear()
                qa_service.reasoning.plan_store = getattr(app.state.search_planner, "plan_store", qa_service.reasoning.plan_store)
            if old_client is not None and hasattr(old_client, "aclose"):
                await old_client.aclose()

    view = _view_from_app(app, settings)
    if persist:
        _save_llm_config(settings, view)
    return view


async def _probe_kis(planner: SearchPlanner) -> dict:
    started = time.perf_counter()
    try:
        plan = await planner._request_plan("a man opening a refrigerator in the kitchen", "en")
        return {
            "ok": True,
            "provider": planner.provider,
            "model": planner.model,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "detail": f"Khởi tạo OK · {plan.global_query_en[:80]}",
        }
    except (SearchPlanError, Exception) as exc:
        return {
            "ok": False,
            "provider": planner.provider,
            "model": planner.model,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "detail": str(exc),
        }


async def _probe_qa(client, provider: str, model: str) -> dict:
    started = time.perf_counter()
    if client is None or not client.is_ready():
        return {
            "ok": False,
            "provider": provider,
            "model": model,
            "latency_ms": 0,
            "detail": "Chưa cấu hình model hoặc API key/endpoint cho QA.",
        }
    try:
        raw = await client.structured(
            'Health check. Return ONLY JSON: {"status": "ok", "ready": true}',
            [],
            time.monotonic() + 15.0,
        )
        ok = isinstance(raw, dict)
        return {
            "ok": ok,
            "provider": provider,
            "model": model,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "detail": "Khởi tạo & phản hồi JSON thành công." if ok else "Phản hồi không phải JSON hợp lệ.",
        }
    except (QAClientError, Exception) as exc:
        return {
            "ok": False,
            "provider": provider,
            "model": model,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "detail": getattr(exc, "message", None) or str(exc),
        }


async def test_llm_connection(app, settings, payload: dict) -> dict:
    target = (payload.get("target") or "both").strip().lower()
    out = {}

    if target in {"kis", "both"}:
        kis_cfg = payload.get("kis")
        if isinstance(kis_cfg, dict):
            provider = _clean_provider(kis_cfg.get("provider"), "gemini")
            model = (kis_cfg.get("model") or "").strip() or _default_model("kis", provider, settings)
            base_url = _validate_url(kis_cfg.get("base_url")) or _default_base_url(provider, settings)
            api_key = (kis_cfg.get("api_key") or "").strip()
            temp_planner = SearchPlanner(settings, provider=provider, model=model, base_url=base_url, api_key=api_key)
            try:
                out["kis"] = await _probe_kis(temp_planner)
            finally:
                await temp_planner.aclose()
        else:
            out["kis"] = await _probe_kis(app.state.search_planner)

    if target in {"qa", "both"}:
        qa_cfg = payload.get("qa")
        if isinstance(qa_cfg, dict):
            provider = _clean_provider(qa_cfg.get("provider"), "gemini")
            model = (qa_cfg.get("model") or "").strip() or _default_model("qa", provider, settings)
            base_url = _validate_url(qa_cfg.get("base_url")) or _default_base_url(provider, settings)
            api_key = (qa_cfg.get("api_key") or "").strip()
            temp_client = _build_qa_client(settings, provider, model, base_url, api_key)
            try:
                out["qa"] = await _probe_qa(temp_client, provider, model)
            finally:
                await temp_client.aclose()
        else:
            view = _view_from_app(app, settings)["qa"]
            qa_service = getattr(app.state, "qa_service", None)
            out["qa"] = await _probe_qa(getattr(qa_service, "client", None), view["provider"], view["model"])

    return out
