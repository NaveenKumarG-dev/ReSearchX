"""FastAPI application factory and HTTP routes for ReSearchX."""

import asyncio
import ipaddress
import re
from collections import deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any
from urllib.parse import urlsplit
from uuid import uuid4

import anyio
from dotenv import load_dotenv
from fastapi import FastAPI, File, Header, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse

from researchx.embeddings import CACHE_ROOT
from researchx.planning import TASKS

from .config import Settings
from .errors import ApiServiceError, register_exception_handlers
from .models import ModelRegistry
from .schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    ErrorResponse,
    HealthResponse,
    PapersResponse,
    PublicConfigResponse,
    ReadinessResponse,
    ScopeUpdateRequest,
    ScopeUpdateResponse,
    SearchRequest,
    SearchResponse,
    SessionResponse,
    SessionStateResponse,
    TurnsResponse,
    UploadResponse,
)
from .service import (
    analyze_papers_sync,
    clear_papers_sync,
    clear_turns_sync,
    get_papers_sync,
    get_session_state_sync,
    get_turns_sync,
    search_passages_sync,
    update_scope_sync,
    upload_papers_sync,
)
from .sessions import SessionManager

_REQ_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_READ_CHUNK = 1024 * 1024


def _trusted_browser_origin(origin: str, configured: tuple[str, ...]) -> bool:
    """Reject browser-originated writes from unrelated websites.

    Requests without Origin are handled separately for non-browser local clients.
    This is not authentication and does not protect against local processes.
    """
    if origin in configured:
        return True
    try:
        url = urlsplit(origin)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.path
            or url.query
            or url.fragment
        ):
            return False
        # Accessing port also validates malformed or out-of-range ports.
        _ = url.port
        if url.hostname.lower() == "localhost":
            return True
        return ipaddress.ip_address(url.hostname).is_loopback
    except ValueError:
        return False


class BrowserOriginMiddleware:
    """Limit cross-site browser writes while preserving non-browser clients."""

    def __init__(self, app, *, allowed_origins: tuple[str, ...]):
        self.app = app
        self.allowed_origins = allowed_origins

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] in {
            "POST",
            "PUT",
            "DELETE",
            "PATCH",
        }:
            origins = [
                value for name, value in scope["headers"] if name.lower() == b"origin"
            ]
            if origins and (
                len(origins) != 1
                or not _trusted_browser_origin(
                    origins[0].decode("latin-1"), self.allowed_origins
                )
            ):
                response = JSONResponse(
                    status_code=403,
                    content={
                        "error": {
                            "code": "UNTRUSTED_ORIGIN",
                            "message": "Browser origin is not allowed.",
                            "request_id": None,
                        }
                    },
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


class UploadLimitMiddleware:
    """Bound multipart bodies before Starlette parses or spools them to disk."""

    def __init__(self, app, *, max_bytes: int, max_concurrent: int):
        self.app = app
        self.max_bytes = max_bytes
        self.slots = asyncio.Semaphore(max_concurrent)

    async def __call__(self, scope, receive, send):
        if not (
            scope["type"] == "http"
            and scope["method"] == "POST"
            and re.fullmatch(r"/api/v1/sessions/[^/]+/papers", scope["path"])
        ):
            await self.app(scope, receive, send)
            return

        async with self.slots:
            messages = deque()
            size = 0
            try:
                async with asyncio.timeout(120):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        size += len(message.get("body", b""))
                        if size > self.max_bytes:
                            response = JSONResponse(
                                status_code=413,
                                content={
                                    "error": {
                                        "code": "UPLOAD_BATCH_TOO_LARGE",
                                        "message": "Upload batch exceeds the server request limit. Upload fewer files at once.",
                                        "request_id": None,
                                    }
                                },
                            )
                            await response(scope, receive, send)
                            return
                        messages.append(message)
                        if not message.get("more_body", False):
                            break
            except TimeoutError:
                response = JSONResponse(
                    status_code=408,
                    content={
                        "error": {
                            "code": "UPLOAD_TIMEOUT",
                            "message": "Upload took too long. Try fewer files.",
                            "request_id": None,
                        }
                    },
                )
                await response(scope, receive, send)
                return

            async def replay():
                if messages:
                    return messages.popleft()
                return await receive()

            await self.app(scope, replay, send)


def _readiness_sync(sessions: SessionManager, cfg: Settings) -> ReadinessResponse:
    return ReadinessResponse(
        active_sessions=sessions.count(),
        max_sessions=cfg.max_sessions,
        gemini_configured=cfg.gemini_configured,
        embed_cache_exists=(CACHE_ROOT / "embed").is_dir(),
        rank_cache_exists=(CACHE_ROOT / "rank").is_dir(),
    )


async def _read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an uploaded file incrementally, failing immediately above max_bytes."""
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = await upload.read(_READ_CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ApiServiceError(
                    413,
                    "UPLOAD_TOO_LARGE",
                    "Choose a PDF of up to 30 MB.",
                )
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        await upload.close()


def create_app(
    *,
    settings: Settings | None = None,
    models: ModelRegistry | None = None,
    llm_factory: Callable[[], Any] | None = None,
) -> FastAPI:
    if settings is None:
        # Load .env before reading Settings so .env values apply without overriding
        # explicit process environment variables (load_dotenv defaults to override=False).
        load_dotenv()
        cfg = Settings.from_env()
    else:
        cfg = settings
        if cfg.load_dotenv_on_start:
            load_dotenv()
    registry = models or ModelRegistry()
    sessions = SessionManager(
        ttl_seconds=cfg.session_ttl_seconds,
        max_sessions=cfg.max_sessions,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await anyio.to_thread.run_sync(sessions.close_all)

    app = FastAPI(
        title="ReSearchX API",
        version="0.1.0",
        description="Session-isolated academic PDF search and cited analysis backend.",
        lifespan=lifespan,
        responses={
            400: {"model": ErrorResponse},
            404: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            429: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
            502: {"model": ErrorResponse},
            504: {"model": ErrorResponse},
        },
    )
    app.state.settings = cfg
    app.state.models = registry
    app.state.sessions = sessions
    app.add_middleware(
        UploadLimitMiddleware,
        max_bytes=cfg.max_upload_request_bytes,
        max_concurrent=cfg.max_concurrent_uploads,
    )
    app.add_middleware(BrowserOriginMiddleware, allowed_origins=cfg.allowed_origins)

    if cfg.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cfg.allowed_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "PUT", "DELETE"],
            allow_headers=["Content-Type", "X-Session-Id", "X-Request-ID"],
            expose_headers=["X-Request-ID"],
        )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        incoming = (request.headers.get("X-Request-ID") or "").strip()
        req_id = incoming if _REQ_ID_RE.fullmatch(incoming) else str(uuid4())
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    register_exception_handlers(app)

    @app.get("/healthz", response_model=HealthResponse, tags=["system"])
    async def healthz():
        return HealthResponse()

    @app.get("/readyz", response_model=ReadinessResponse, tags=["system"])
    async def readyz():
        return await anyio.to_thread.run_sync(_readiness_sync, sessions, cfg)

    @app.get(
        "/api/v1/config", response_model=PublicConfigResponse, tags=["configuration"]
    )
    async def public_config():
        return PublicConfigResponse(
            modes=["Ask", "Search", "Summarize", "Compare", "Research gaps"],
            analysis_tasks=dict(TASKS),
            ranking_options=["MiniLM-L6", "MiniLM-L12", "Hybrid only"],
            max_upload_bytes=cfg.max_upload_bytes,
            max_upload_request_bytes=cfg.max_upload_request_bytes,
            max_files_per_upload=cfg.max_files_per_upload,
            max_papers_per_session=cfg.max_papers_per_session,
            max_analysis_papers=cfg.max_analysis_papers,
            max_turns_per_session=cfg.max_turns_per_session,
            max_question_chars=cfg.max_question_chars,
            gemini_configured=cfg.gemini_configured,
            gemini_model=cfg.gemini_model,
        )

    @app.post(
        "/api/v1/sessions",
        response_model=SessionResponse,
        status_code=201,
        tags=["sessions"],
    )
    async def create_session():
        def _create():
            sess = sessions.create()
            return sess.to_response(cfg.session_ttl_seconds)

        return await anyio.to_thread.run_sync(_create)

    @app.get(
        "/api/v1/sessions/{session_id}",
        response_model=SessionStateResponse,
        tags=["sessions"],
    )
    async def get_session(
        session_id: str,
        x_session_id: Annotated[str | None, Header()] = None,
    ):
        return await anyio.to_thread.run_sync(
            get_session_state_sync,
            sessions,
            session_id,
            x_session_id,
            cfg.session_ttl_seconds,
        )

    @app.delete(
        "/api/v1/sessions/{session_id}",
        status_code=204,
        tags=["sessions"],
    )
    async def delete_session(
        session_id: str,
        x_session_id: Annotated[str | None, Header()] = None,
    ):
        await anyio.to_thread.run_sync(sessions.delete, session_id, x_session_id)
        return Response(status_code=204)

    @app.get(
        "/api/v1/sessions/{session_id}/papers",
        response_model=PapersResponse,
        tags=["papers"],
    )
    async def list_papers(
        session_id: str,
        x_session_id: Annotated[str | None, Header()] = None,
    ):
        papers, scope = await anyio.to_thread.run_sync(
            get_papers_sync, sessions, session_id, x_session_id
        )
        return PapersResponse(papers=papers, selected_scope=scope)

    @app.post(
        "/api/v1/sessions/{session_id}/papers",
        response_model=UploadResponse,
        tags=["papers"],
    )
    async def upload_papers(
        session_id: str,
        files: list[UploadFile] = File(...),  # noqa: B008
        x_session_id: Annotated[str | None, Header()] = None,
    ):
        if not files:
            raise ApiServiceError(400, "NO_FILES", "Upload at least one PDF file.")
        if len(files) > cfg.max_files_per_upload:
            for item in files:
                await item.close()
            raise ApiServiceError(
                400,
                "TOO_MANY_FILES",
                f"Upload at most {cfg.max_files_per_upload} PDF files at once.",
            )
        # Validate session exists/matches before buffering uploads
        await anyio.to_thread.run_sync(sessions.get, session_id, x_session_id)
        payloads: list[tuple[str, bytes]] = []
        for idx, item in enumerate(files):
            try:
                data = await _read_upload_bounded(item, cfg.max_upload_bytes)
            except BaseException:
                for rest in files[idx + 1 :]:
                    await rest.close()
                raise
            payloads.append((item.filename or "paper.pdf", data))
        return await anyio.to_thread.run_sync(
            upload_papers_sync,
            sessions,
            session_id,
            x_session_id,
            payloads,
            cfg,
            registry,
        )

    @app.put(
        "/api/v1/sessions/{session_id}/scope",
        response_model=ScopeUpdateResponse,
        tags=["papers"],
    )
    async def set_scope(
        session_id: str,
        req: ScopeUpdateRequest,
        x_session_id: Annotated[str | None, Header()] = None,
    ):
        selected_scope, cleared = await anyio.to_thread.run_sync(
            update_scope_sync, sessions, session_id, x_session_id, req.paper_ids
        )
        return ScopeUpdateResponse(selected_scope=selected_scope, turns_cleared=cleared)

    @app.delete(
        "/api/v1/sessions/{session_id}/papers",
        status_code=204,
        tags=["papers"],
    )
    async def clear_papers(
        session_id: str,
        x_session_id: Annotated[str | None, Header()] = None,
    ):
        await anyio.to_thread.run_sync(
            clear_papers_sync, sessions, session_id, x_session_id
        )
        return Response(status_code=204)

    @app.get(
        "/api/v1/sessions/{session_id}/turns",
        response_model=TurnsResponse,
        tags=["evidence"],
    )
    async def list_turns(
        session_id: str,
        x_session_id: Annotated[str | None, Header()] = None,
    ):
        turns = await anyio.to_thread.run_sync(
            get_turns_sync, sessions, session_id, x_session_id
        )
        return TurnsResponse(turns=turns)

    @app.delete(
        "/api/v1/sessions/{session_id}/turns",
        status_code=204,
        tags=["evidence"],
    )
    async def clear_turns(
        session_id: str,
        x_session_id: Annotated[str | None, Header()] = None,
    ):
        await anyio.to_thread.run_sync(
            clear_turns_sync, sessions, session_id, x_session_id
        )
        return Response(status_code=204)

    @app.post(
        "/api/v1/sessions/{session_id}/search",
        response_model=SearchResponse,
        tags=["retrieval"],
    )
    async def search(
        session_id: str,
        req: SearchRequest,
        x_session_id: Annotated[str | None, Header()] = None,
    ):
        return await anyio.to_thread.run_sync(
            search_passages_sync, sessions, session_id, x_session_id, req, cfg, registry
        )

    @app.post(
        "/api/v1/sessions/{session_id}/analyze",
        response_model=AnalyzeResponse,
        tags=["analysis"],
    )
    async def run_analysis(
        session_id: str,
        req: AnalyzeRequest,
        x_session_id: Annotated[str | None, Header()] = None,
    ):
        return await anyio.to_thread.run_sync(
            analyze_papers_sync,
            sessions,
            session_id,
            x_session_id,
            req,
            cfg,
            llm_factory,
        )

    return app
