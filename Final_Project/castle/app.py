from contextlib import asynccontextmanager
import os
import time
from typing import Literal

import anyio
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .auto_answer import (AutoAnswer, AutoAnswerError, GEMINI_PRIMARY, OLLAMA_FRAME_MODEL, hint_deadline,
                          remaining_hint_time, verification_models)
from .config import load_config
from .dres import DresGateway, DresError
from .index import HYBRID_MODES, PEOPLE_MODE, SearchIndex
from .search_log import SearchLog
from .siglip2 import SIGLIP2_MODEL


SearchMode = Literal["clip", "hybrid", "siglip2", "siglip2_hybrid", PEOPLE_MODE]


class SearchBody(BaseModel):
    query: str = Field(default="", max_length=2000)
    k: int = Field(default=60, ge=1, le=200)
    batch: str = ""
    hour: int | None = Field(default=None, ge=0, le=23)
    image_key: str | None = None
    mode: SearchMode | None = None
    task_ref: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class RerankBody(SearchBody):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=2000)
    image_key: None = None
    depth: Literal[8, 16, 32] = 8
    parent_search_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")


class LoginBody(BaseModel):
    mode: str = "mock"
    username: str = Field(default="", max_length=200)
    password: str = Field(default="", max_length=1000)


class SelectionBody(BaseModel):
    evaluation: str = Field(max_length=200)


class SubmitBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(max_length=100)
    confirmed: bool = False
    task_ref: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class SubmitTextBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(max_length=2000)
    confirmed: bool = False
    task_ref: str = Field(pattern=r"^[a-f0-9]{64}$")


class AutoModeBody(SelectionBody):
    enabled: bool


class AutoHintBody(BaseModel):
    hint: str = Field(min_length=1, max_length=2000)
    task_ref: str = Field(pattern=r"^[a-f0-9]{64}$")
    mode: SearchMode | None = None


class AutoCommitBody(BaseModel):
    ticket: str = Field(pattern=r"^[a-zA-Z0-9_-]{32}$")


class FrameReviewBody(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    key: str = Field(min_length=1, max_length=100)
    kind: Literal["KIS", "QA"]
    hint: str = Field(min_length=1, max_length=2000)
    provider: Literal["ollama", "gemini"] = "ollama"


def create_app(cfg=None, index_factory=SearchIndex, gateway_factory=DresGateway,
               auto_answer_factory=AutoAnswer, *, enable_hint_pipeline=None, review_answer_factory=AutoAnswer):
    cfg = cfg or load_config()
    if enable_hint_pipeline is None:
        enable_hint_pipeline = os.environ.get("CASTLE_ENABLE_HINT_PIPELINE") == "1"

    @asynccontextmanager
    async def lifespan(app):
        try:
            app.state.index = index_factory(cfg)
            app.state.index_error = None
        except (OSError, ValueError, KeyError) as exc:
            app.state.index = None
            app.state.index_error = str(exc)
        app.state.siglip2_error = None
        if app.state.index is not None and cfg.siglip2_dir:
            try:
                app.state.index.load_siglip2()
            except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
                app.state.siglip2_error = str(exc)[:300]
            else:
                app.state.index.load_people_metadata()
        app.state.gateway = gateway_factory(cfg)
        app.state.search_log = SearchLog(cfg.artifacts_dir)
        app.state.auto_answer = None
        app.state.auto_error = None
        if enable_hint_pipeline:
            try:
                app.state.auto_answer = auto_answer_factory(cfg)
            except ValueError as exc:
                app.state.auto_error = str(exc)
        local_model = os.environ.get("CASTLE_OLLAMA_FRAME_MODEL", OLLAMA_FRAME_MODEL).strip() or OLLAMA_FRAME_MODEL
        app.state.review_services = {"ollama": review_answer_factory(cfg, provider="ollama", model=local_model)}
        if os.environ.get("CASTLE_ENABLE_PAID_REVIEW") == "1" and os.environ.get("GEMINI_API_KEY", "").strip():
            service = review_answer_factory(cfg, provider="gemini", model=GEMINI_PRIMARY)
            service.thinking = "LOW"
            service.fallback_model = None
            app.state.review_services["gemini"] = service
        app.state.review_limiter = anyio.CapacityLimiter(1)
        try:
            yield
        finally:
            app.state.gateway.close()
            if app.state.auto_answer is not None:
                app.state.auto_answer.close()
            for service in app.state.review_services.values():
                service.close()

    app = FastAPI(title="Castle Local · DS314", lifespan=lifespan)

    @app.middleware("http")
    async def same_origin(request, call_next):
        origin = request.headers.get("origin")
        if request.method == "POST" and origin and origin != str(request.base_url).rstrip("/"):
            return Response("Origin khong hop le", status_code=403)
        return await call_next(request)

    def index():
        if app.state.index is None:
            raise HTTPException(503, "Chua co index hop le. Chay python -m castle build, sau do khoi dong lai.")
        return app.state.index

    def gateway_session(request):
        return app.state.gateway.session(request.cookies.get("castle_session"))

    def search_context(request, task_ref):
        try:
            session = gateway_session(request)
        except DresError:
            session = None
        return DresGateway.search_context(session, task_ref)

    def record_search(idx, parameters, context, results, start, *, source="search",
                      hint=None, status_code=200, rerank=None):
        took_ms = round((time.perf_counter() - start) * 1000)
        mode = idx.effective_mode(parameters["mode"], parameters["query"], parameters.get("image_key"))
        search_id = app.state.search_log.record(
            source=source, request=parameters, context=context, search_mode=mode,
            index_generation=idx.search_generation(mode), results=results, took_ms=took_ms,
            hint=hint, status_code=status_code, rerank=rerank)
        return {"took_ms": took_ms, "search_mode": mode, "search_id": search_id}

    def requested_search_mode(idx, mode):
        return mode or (idx.default_search_mode if idx.siglip2 else "clip")

    @app.exception_handler(DresError)
    async def dres_exception(request, exc):
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    @app.get("/api/status")
    def status():
        idx = app.state.index
        matcher = idx.metadata_matcher if idx else None
        siglip = idx.siglip2 if idx else None
        encoder = siglip.encoder if siglip else idx.encoder if idx else None
        return {"ready": idx is not None, "index_error": app.state.index_error,
                "model": SIGLIP2_MODEL if siglip else cfg.model_id,
                "device_setting": siglip.device if siglip else cfg.device,
                "device": encoder.device if encoder else "Chua nap model",
                "default_search_mode": idx.default_search_mode if idx else "clip",
                "siglip2": {"available": siglip is not None, "error": app.state.siglip2_error,
                            "generation": siglip.generation if siglip else None},
                "stats": idx.stats if idx else None,
                "batches": sorted({r["batch"] for r in idx.records}) if idx else [],
                "metadata": {"available": matcher is not None,
                             "coverage": matcher.coverage if matcher else 0,
                             "test_cards_hidden": len(idx.hidden_filenames) if idx else 0,
                             "people_available": idx is not None and idx.people_matcher is not None,
                             "people_error": idx.people_error if idx else None,
                             "error": idx.metadata_error if idx else None},
                "dres_url": cfg.dres_url, "collection": cfg.collection,
                "hint_pipeline": enable_hint_pipeline,
                "qwen_rerank": True,
                "frame_review": {provider: service.model for provider, service in app.state.review_services.items()},
                "auto_provider": app.state.auto_answer.provider if app.state.auto_answer else None,
                "auto_model": getattr(app.state.auto_answer, "model", None),
                "auto_fallback_model": getattr(app.state.auto_answer, "fallback_model", None),
                "auto_thinking": (getattr(app.state.auto_answer, "thinking", None)
                                  if getattr(app.state.auto_answer, "provider", None) == "gemini" else None),
                "kis_verification": getattr(app.state.auto_answer, "kis_verification", None),
                "auto_budget_seconds": cfg.auto_budget_seconds,
                "search_log": str(app.state.search_log.path.relative_to(cfg.artifacts_dir))}

    @app.post("/api/search")
    def search(body: SearchBody, request: Request):
        start = time.perf_counter()
        idx = index()
        parameters = body.model_dump(exclude={"task_ref"})
        parameters["mode"] = requested_search_mode(idx, body.mode)
        context = search_context(request, body.task_ref)
        try:
            results = idx.search(**parameters)
        except KeyError:
            record_search(idx, parameters, context, [], start, status_code=404)
            raise HTTPException(404, "Khong tim thay anh.") from None
        except (RuntimeError, ValueError, ImportError, OSError) as exc:
            record_search(idx, parameters, context, [], start, status_code=503)
            raise HTTPException(503, "Khong nap/ma hoa duoc model. Chay doctor va xem terminal: " + str(exc)[:300]) from None
        logged = record_search(idx, parameters, context, results, start)
        if logged["search_mode"] == PEOPLE_MODE:
            notice = "Xếp hạng theo điểm ảnh, metadata theo trường và chi tiết thuộc cùng một người."
        elif logged["search_mode"] in HYBRID_MODES:
            notice = "Điểm ảnh và điểm BM25 dùng để xếp hạng."
        else:
            notice = "Điểm cosine dùng để xếp hạng. Ưu tiên mô tả tiếng Anh ngắn."
        return {"results": results, "notice": notice, **logged, "task_logged": bool(context.get("task_ref"))}

    @app.post("/api/search/rerank")
    async def rerank_search(body: RerankBody, request: Request):
        start = time.perf_counter()
        idx = index()
        params = body.model_dump(exclude={"depth", "parent_search_id", "task_ref"})
        params["mode"] = requested_search_mode(idx, body.mode)
        context = search_context(request, body.task_ref)
        service = app.state.review_services["ollama"]
        limiter = app.state.review_limiter
        try:
            limiter.acquire_nowait()
        except anyio.WouldBlock:
            raise HTTPException(409, "Qwen đang kiểm ảnh. Chờ lượt đang chạy hoàn tất.") from None
        token = hint_deadline.set(time.monotonic() + {8: 24, 16: 42, 32: 75}[body.depth])
        try:
            def compare():
                results = idx.search(**(params | {"k": max(body.k, body.depth)}))
                if not results:
                    raise HTTPException(404, "Không có ảnh trong bộ lọc hiện tại.")
                candidates = [idx.record(row["key"]) for row in results[:body.depth]]
                conditions, matches = service.match_frames(body.query, candidates)
                return results, conditions, matches

            results, conditions, matches = await anyio.to_thread.run_sync(compare)
        except TimeoutError:
            raise HTTPException(504, "Qwen đã hết thời gian xếp lại. Thử giảm số ảnh cần kiểm.") from None
        except (AutoAnswerError, OSError, RuntimeError, ValueError, ImportError) as exc:
            raise HTTPException(503, str(exc)[:300]) from None
        finally:
            hint_deadline.reset(token)
            limiter.release()

        checked = []
        for rank, (result, checks) in enumerate(zip(results[:body.depth], matches, strict=True), 1):
            mark = {"before": rank, "checks": checks}
            checked.append(result | {"qwen": mark})
        checked.sort(key=lambda result: ("no" in result["qwen"]["checks"], -result["qwen"]["checks"].count("yes")))
        ranked = (checked + results[body.depth:])[:body.k]
        summary = {"model": service.model, "depth": len(checked), "conditions": conditions,
                   "parent_search_id": body.parent_search_id}
        logged = record_search(idx, params, context, ranked, start, source="rerank_qwen", rerank=summary)
        return {"results": ranked, "rerank": summary, **logged}

    @app.get("/api/neighbors/{key}")
    def neighbors(key: str):
        try:
            return {"results": index().neighbors(key)}
        except KeyError:
            raise HTTPException(404, "Khong tim thay anh.") from None

    @app.post("/api/image/review")
    async def review_image(body: FrameReviewBody):
        service = app.state.review_services.get(body.provider)
        if service is None:
            raise HTTPException(403, "Phiên này chưa bật kiểm ảnh qua Gemini.")
        idx = index()
        try:
            record = idx.record(body.key)
        except KeyError:
            raise HTTPException(404, "Không tìm thấy ảnh.") from None
        limiter = app.state.review_limiter
        try:
            limiter.acquire_nowait()
        except anyio.WouldBlock:
            raise HTTPException(409, "Đang kiểm một ảnh khác. Hãy chờ kết quả rồi thử lại.") from None
        token = hint_deadline.set(time.monotonic() + cfg.auto_budget_seconds)
        try:
            review = await anyio.to_thread.run_sync(service.review_frame, body.kind, body.hint, record)
        except TimeoutError:
            raise HTTPException(504, "Đã hết thời gian kiểm ảnh. Ảnh vẫn có thể xem và xác nhận bằng tay.") from None
        except (AutoAnswerError, OSError) as exc:
            raise HTTPException(503, str(exc)[:300]) from None
        finally:
            hint_deadline.reset(token)
            limiter.release()
        return {"key": body.key, "kind": body.kind, "model": service.model, **review.model_dump()}

    @app.get("/api/image/{key}")
    def image(key: str, thumb: bool = False):
        try:
            record = index().record(key)
        except KeyError:
            raise HTTPException(404, "Khong tim thay anh.") from None
        source = (cfg.data_dir / record["path"]).resolve()
        if not source.is_relative_to(cfg.data_dir.resolve()):
            raise HTTPException(403)
        path = cfg.artifacts_dir / "thumbs" / (record["fingerprint"]+".jpg") if thumb else source
        if not path.is_file():
            raise HTTPException(404, "Anh da bi di chuyen. Build lai index.")
        return FileResponse(path, headers={"Cache-Control": "private, max-age=3600"})

    @app.post("/api/dres/login")
    def login(body: LoginBody, request: Request, response: Response):
        token = app.state.gateway.login(body.mode, body.username, body.password)
        previous = request.cookies.get("castle_session")
        if previous:
            app.state.gateway.sessions.pop(previous, None)
        response.set_cookie("castle_session", token, httponly=True, samesite="strict", max_age=8*3600)
        session = app.state.gateway.session(token)
        return {"mode": session.mode, "username": session.username,
                "evaluations": app.state.gateway.evaluations(session)}

    @app.get("/api/dres/status")
    def dres_status(request: Request):
        try:
            session = gateway_session(request)
        except DresError:
            return {"logged_in": False}
        return {"logged_in": True, "mode": session.mode, "username": session.username,
                "evaluation": session.evaluation, "history": session.history[:30],
                "auto_enabled": session.auto_enabled}

    @app.get("/api/dres/evaluations")
    def evaluations(request: Request):
        return app.state.gateway.evaluations(gateway_session(request))

    @app.post("/api/dres/select")
    def select(body: SelectionBody, request: Request):
        session = gateway_session(request)
        app.state.gateway.select(session, body.evaluation)
        return {"evaluation": session.evaluation}

    @app.get("/api/dres/task")
    def task(request: Request):
        return app.state.gateway.task_status(gateway_session(request))

    @app.post("/api/dres/submit")
    def submit(body: SubmitBody, request: Request):
        if not body.confirmed:
            raise HTTPException(400, "Can xac nhan anh truoc khi nop.")
        session = gateway_session(request)
        try:
            record = index().record(body.key)
        except KeyError:
            raise HTTPException(404, "Khong tim thay anh.") from None
        return app.state.gateway.submit(session, record, body.task_ref)

    @app.post("/api/dres/submit-text")
    def submit_text(body: SubmitTextBody, request: Request):
        if not body.confirmed:
            raise HTTPException(400, "Cần xác nhận đáp án trước khi nộp.")
        return app.state.gateway.submit_text(gateway_session(request), body.text, body.task_ref)

    @app.post("/api/dres/auto/mode")
    def auto_mode(body: AutoModeBody, request: Request):
        if not enable_hint_pipeline:
            raise HTTPException(403, "Phiên này dùng tìm ảnh local và kiểm ảnh theo yêu cầu.")
        return {"auto_enabled": app.state.gateway.set_auto(
            gateway_session(request), body.evaluation, body.enabled)}

    @app.post("/api/dres/auto/prepare")
    async def auto_prepare(body: AutoHintBody, request: Request):
        hint = body.hint.strip()
        if not hint:
            raise HTTPException(400, "Nhập gợi ý hoặc câu hỏi đang hiển thị.")
        session = gateway_session(request)
        answerer = app.state.auto_answer
        if answerer is None:
            raise HTTPException(503, app.state.auto_error or "Chưa cấu hình model.")
        idx = index()
        gateway = app.state.gateway
        checklist = getattr(answerer, "kis_verification", None) == "checklist"

        def prepare_candidates():
            remaining_hint_time()
            with session.lock:
                ticket, kind = gateway.begin_auto(session, body.task_ref, deadline=deadline)
                context = DresGateway.search_context(session, body.task_ref)
            query = answerer.search_query(kind, hint)
            gateway.save_auto(session, ticket, body.task_ref, kind, None, deadline=deadline)
            remaining_hint_time()
            start = time.perf_counter()
            parameters = {"query": query, "k": 24, "mode": requested_search_mode(idx, body.mode)}
            matches = idx.search(**parameters)
            logged = record_search(idx, parameters, context, matches, start, source="hint", hint=hint)
            candidates = [idx.record(match["key"]) for match in matches
                          if match["item_name"] and not match["ambiguous_item"]][:8]
            return ticket, kind, query, matches, candidates, logged

        def verify_candidates(ticket, kind, candidates):
            models = []
            token = verification_models.set(models)
            try:
                decision = answerer.verify(kind, hint, candidates)
            finally:
                verification_models.reset(token)
            can_send = kind == "KIS" and not checklist
            gateway.save_auto(session, ticket, body.task_ref, kind, decision if can_send else None, deadline=deadline)
            return decision, ticket if can_send else None, list(dict.fromkeys(models))

        deadline = time.monotonic() + cfg.auto_budget_seconds
        deadline_token = hint_deadline.set(deadline)
        prepared = False
        verification_error = None
        decision = None
        try:
            with anyio.fail_after(cfg.auto_budget_seconds):
                ticket, kind, query, matches, candidates, logged = await anyio.to_thread.run_sync(
                    prepare_candidates, abandon_on_cancel=True)
                prepared = True
                decision, ticket, models = await anyio.to_thread.run_sync(verify_candidates, ticket, kind, candidates,
                                                                          abandon_on_cancel=True)
        except TimeoutError:
            if not prepared:
                raise HTTPException(504, "Đã hết thời gian xử lý gợi ý. Dùng Tìm ảnh hoặc thử mức gợi ý mới.") from None
            verification_error = "Đã hết thời gian kiểm chứng."
        except (AutoAnswerError, RuntimeError, OSError, ValueError, ImportError) as exc:
            if not prepared:
                raise HTTPException(503, str(exc)[:300]) from None
            verification_error = str(exc)[:300]
        finally:
            hint_deadline.reset(deadline_token)
        preview = None
        if verification_error is None and decision is not None:
            fallback = getattr(answerer, "fallback_model", None)
            preview = {"evidence": idx.public(decision.record), "observation": decision.observation,
                       "answer": decision.answer if kind == "QA" else decision.record["item_name"],
                       "models": models or ([answerer.model] if getattr(answerer, "model", None) else []),
                       "used_fallback": fallback in models}
        return {"ticket": ticket if preview else None, "kind": kind, "query": query,
                "results": matches, "preview": preview, "verification_error": verification_error, **logged}

    @app.post("/api/dres/auto/commit")
    def auto_commit(body: AutoCommitBody, request: Request):
        return app.state.gateway.commit_auto(gateway_session(request), body.ticket)

    @app.post("/api/dres/logout")
    def logout(request: Request, response: Response):
        # Local logout only, avoiding invalidating the same session in DRES Viewer.
        app.state.gateway.sessions.pop(request.cookies.get("castle_session"), None)
        response.delete_cookie("castle_session")
        return {"ok": True}

    app.mount("/", StaticFiles(directory=cfg.root / "web", html=True), name="web")
    return app
