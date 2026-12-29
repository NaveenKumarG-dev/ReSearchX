"""Synchronous domain service functions executed off the asyncio event loop."""

from collections.abc import Callable
from typing import Any

from researchx.assistant import analyze
from researchx.domain import LibraryError, Paper
from researchx.library import Library
from researchx.neural import DEPTH, L6, L12, rerank, search_order, z_fusion_order

from .config import Settings
from .errors import ApiServiceError, map_provider_error
from .models import ModelRegistry
from .schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    AnswerDTO,
    CitationDTO,
    FindingDTO,
    PaperDTO,
    PassageDTO,
    SearchRequest,
    SearchResponse,
    SessionStateResponse,
    TurnDTO,
    UploadFileResult,
    UploadResponse,
)
from .sessions import ManagedLibrary, SessionData, SessionManager


def _paper_dto(paper: Paper) -> PaperDTO:
    return PaperDTO(
        id=paper.id,
        name=paper.name,
        pages=paper.pages,
        skipped=list(paper.skipped),
        passages=paper.passages,
    )


def _list_papers_locked(session: SessionData) -> tuple[list[PaperDTO], list[str]]:
    if session.managed_library is None:
        return [], []
    papers = [_paper_dto(p) for p in session.managed_library.library.papers.values()]
    return papers, list(session.selected_scope)


def _resolve_scope_locked(
    session: SessionData, requested: list[str] | None
) -> list[str]:
    if session.managed_library is None or not session.managed_library.library.papers:
        raise ApiServiceError(400, "NO_PAPERS", "Index at least one paper first.")
    scope = (
        list(dict.fromkeys(requested))
        if requested is not None
        else list(session.selected_scope)
    )
    if not scope:
        raise ApiServiceError(400, "EMPTY_SCOPE", "Select at least one paper.")
    unknown = [
        pid for pid in scope if pid not in session.managed_library.library.papers
    ]
    if unknown:
        raise ApiServiceError(
            400, "UNKNOWN_PAPER", "Selected paper is not indexed in this session."
        )
    return scope


def _append_turn_locked(session: SessionData, turn: TurnDTO, max_turns: int) -> int:
    session.turns = (session.turns + [turn])[-max_turns:]
    return len(session.turns)


def _persist_if_current_locked(
    session: SessionData,
    turn: TurnDTO,
    *,
    expected_gen: int,
    expected_epoch: int,
    max_turns: int,
) -> tuple[int, bool]:
    """Persist a turn only if neither library nor scope changed mid-flight."""
    if (
        session.closed
        or session.library_generation != expected_gen
        or session.scope_epoch != expected_epoch
    ):
        return len(session.turns), False
    return _append_turn_locked(session, turn, max_turns), True


def get_session_state_sync(
    sessions: SessionManager,
    session_id: str,
    header_session_id: str | None,
    ttl_seconds: int,
) -> SessionStateResponse:
    sess = sessions.get(session_id, header_session_id)
    base = sess.to_response(ttl_seconds)
    with sess.operation(), sess.lock:
        if sess.closed:
            raise ApiServiceError(
                404, "SESSION_NOT_FOUND", "Session was not found or has expired."
            )
        paper_count = (
            len(sess.managed_library.library.papers) if sess.managed_library else 0
        )
        scope = list(sess.selected_scope)
        turn_count = len(sess.turns)
    return SessionStateResponse(
        **base.model_dump(),
        paper_count=paper_count,
        selected_scope=scope,
        turn_count=turn_count,
    )


def get_papers_sync(
    sessions: SessionManager, session_id: str, header_session_id: str | None
) -> tuple[list[PaperDTO], list[str]]:
    session = sessions.get(session_id, header_session_id)
    with session.operation(), session.lock:
        return _list_papers_locked(session)


def upload_papers_sync(
    sessions: SessionManager,
    session_id: str,
    header_session_id: str | None,
    files: list[tuple[str, bytes]],
    settings: Settings,
    models: ModelRegistry,
) -> UploadResponse:
    if not files:
        raise ApiServiceError(400, "NO_FILES", "Upload at least one PDF file.")
    if len(files) > settings.max_files_per_upload:
        raise ApiServiceError(
            400,
            "TOO_MANY_FILES",
            f"Upload at most {settings.max_files_per_upload} PDF files at once.",
        )

    session = sessions.get(session_id, header_session_id)
    results: list[UploadFileResult] = []
    had_error = False
    with session.operation(), session.lock:
        if session.closed:
            raise ApiServiceError(
                404, "SESSION_NOT_FOUND", "Session was not found or has expired."
            )
        for filename, data in files:
            safe_name = (filename or "paper.pdf").strip() or "paper.pdf"
            if len(data) > settings.max_upload_bytes:
                had_error = True
                results.append(
                    UploadFileResult(
                        filename=safe_name,
                        status="error",
                        error_code="UPLOAD_TOO_LARGE",
                        message="Choose a PDF of up to 30 MB.",
                    )
                )
                continue
            try:
                if session.managed_library is None:
                    session.library_generation += 1
                    session.managed_library = ManagedLibrary(
                        library=Library(models.embedder()),
                        generation=session.library_generation,
                    )
                lib = session.managed_library.library
                before = len(lib.papers)
                paper = lib.add(safe_name, data)
                dto = _paper_dto(paper)
                if len(lib.papers) == before:
                    results.append(
                        UploadFileResult(
                            filename=safe_name,
                            status="duplicate",
                            message="Already indexed",
                            paper=dto,
                        )
                    )
                else:
                    session.scope_epoch += 1
                    session.turns = []
                    session.selected_scope = list(lib.papers.keys())
                    results.append(
                        UploadFileResult(
                            filename=safe_name,
                            status="indexed",
                            message="Indexed",
                            paper=dto,
                        )
                    )
            except LibraryError as err:
                had_error = True
                results.append(
                    UploadFileResult(
                        filename=safe_name,
                        status="error",
                        error_code="INVALID_PDF",
                        message=str(err),
                    )
                )
            except Exception:  # noqa: BLE001 - sanitize unexpected indexing errors
                had_error = True
                results.append(
                    UploadFileResult(
                        filename=safe_name,
                        status="error",
                        error_code="INDEXING_FAILED",
                        message="Indexing failed. Check model download access and SQLite extension support.",
                    )
                )
        papers, selected_scope = _list_papers_locked(session)
    return UploadResponse(
        results=results,
        papers=papers,
        selected_scope=selected_scope,
        had_error=had_error,
    )


def update_scope_sync(
    sessions: SessionManager,
    session_id: str,
    header_session_id: str | None,
    paper_ids: list[str],
) -> tuple[list[str], bool]:
    session = sessions.get(session_id, header_session_id)
    deduped = list(dict.fromkeys(paper_ids))
    with session.operation(), session.lock:
        if session.closed:
            raise ApiServiceError(
                404, "SESSION_NOT_FOUND", "Session was not found or has expired."
            )
        if deduped:
            if session.managed_library is None:
                raise ApiServiceError(
                    400, "UNKNOWN_PAPER", "No papers are indexed in this session."
                )
            if any(
                pid not in session.managed_library.library.papers for pid in deduped
            ):
                raise ApiServiceError(
                    400,
                    "UNKNOWN_PAPER",
                    "Selected paper is not indexed in this session.",
                )
        cleared = frozenset(deduped) != frozenset(session.selected_scope)
        session.selected_scope = deduped
        if cleared:
            session.scope_epoch += 1
            session.turns = []
        return list(session.selected_scope), cleared


def clear_papers_sync(
    sessions: SessionManager, session_id: str, header_session_id: str | None
) -> None:
    session = sessions.get(session_id, header_session_id)
    with session.operation(), session.lock:
        managed = session.managed_library
        session.managed_library = None
        session.selected_scope = []
        session.turns = []
        session.library_generation += 1
        session.scope_epoch += 1
    # Non-blocking retire: if an in-flight search/analyze still holds a lease,
    # the library stays open until that lease exits, then closes exactly once.
    if managed is not None:
        managed.retire()


def get_turns_sync(
    sessions: SessionManager, session_id: str, header_session_id: str | None
) -> list[TurnDTO]:
    session = sessions.get(session_id, header_session_id)
    with session.operation(), session.lock:
        return list(session.turns)


def clear_turns_sync(
    sessions: SessionManager, session_id: str, header_session_id: str | None
) -> None:
    session = sessions.get(session_id, header_session_id)
    with session.operation(), session.lock:
        session.turns = []


def search_passages_sync(
    sessions: SessionManager,
    session_id: str,
    header_session_id: str | None,
    req: SearchRequest,
    settings: Settings,
    models: ModelRegistry,
) -> SearchResponse:
    query_text = req.query.strip()
    if not query_text:
        raise ApiServiceError(400, "EMPTY_QUERY", "Enter a search term.")

    session = sessions.get(session_id, header_session_id)
    with session.operation():
        with session.lock:
            if session.closed:
                raise ApiServiceError(
                    404, "SESSION_NOT_FOUND", "Session was not found or has expired."
                )
            scope = _resolve_scope_locked(session, req.paper_ids)
            deep = req.ranking == "MiniLM-L12"
            if deep and len(scope) != 1:
                raise ApiServiceError(
                    400,
                    "INVALID_RANKING_SCOPE",
                    "MiniLM-L12 is available only when a single paper is selected.",
                )
            depth = 32 if deep else DEPTH
            managed = session.managed_library
            assert managed is not None
            expected_gen = managed.generation
            expected_epoch = session.scope_epoch
            with managed.lease() as lib:
                candidates = lib.search(
                    [query_text], scope, limit=max(depth, req.limit)
                )

        warning: str | None = None
        if req.ranking != "Hybrid only" and len(candidates) > 1:
            try:
                ranker = models.reranker(L12 if deep else L6)
                candidates = rerank(
                    ranker,
                    query_text,
                    candidates,
                    ordering=z_fusion_order if deep else search_order,
                    depth=depth,
                )
            except Exception:  # noqa: BLE001 - optional model, preserve hybrid results
                warning = (
                    "MiniLM unavailable. Showing hybrid results. "
                    "Check the model download or disable reranking."
                )

        passages = [
            PassageDTO(
                paper_id=str(doc.metadata["id"]),
                name=str(doc.metadata["name"]),
                page=int(doc.metadata["page"]),
                text=doc.page_content,
                score=float(doc.metadata["score"]) if "score" in doc.metadata else None,
            )
            for doc in candidates[: req.limit]
        ]
        turn = TurnDTO(
            mode="Search", question=query_text, results=passages, warning=warning
        )
        with session.lock:
            turn_count, persisted = _persist_if_current_locked(
                session,
                turn,
                expected_gen=expected_gen,
                expected_epoch=expected_epoch,
                max_turns=settings.max_turns_per_session,
            )
    return SearchResponse(
        turn=turn, turn_count=turn_count, warning=warning, persisted=persisted
    )


def analyze_papers_sync(
    sessions: SessionManager,
    session_id: str,
    header_session_id: str | None,
    req: AnalyzeRequest,
    settings: Settings,
    llm_factory: Callable[[], Any] | None = None,
) -> AnalyzeResponse:
    query_text = req.question.strip()
    session = sessions.get(session_id, header_session_id)
    with session.operation():
        with session.lock:
            if session.closed:
                raise ApiServiceError(
                    404, "SESSION_NOT_FOUND", "Session was not found or has expired."
                )
            scope = _resolve_scope_locked(session, req.paper_ids)
            if req.mode == "Compare" and len(scope) < 2:
                raise ApiServiceError(
                    400, "INVALID_SCOPE", "Select at least two papers to compare."
                )
            if len(scope) > settings.max_analysis_papers:
                raise ApiServiceError(
                    400,
                    "INVALID_SCOPE",
                    "Select at most eight papers for analysis. Search supports all indexed papers.",
                )
            if req.mode == "Ask" and not query_text:
                raise ApiServiceError(400, "EMPTY_QUERY", "Enter a research question.")
            history = (
                [
                    {
                        "request": t.question or t.mode,
                        "answer": [f.statement for f in t.answer.findings][:8],
                    }
                    for t in session.turns
                    if t.answer is not None
                ]
                if req.mode == "Ask"
                else []
            )
            managed = session.managed_library
            assert managed is not None
            expected_gen = managed.generation
            expected_epoch = session.scope_epoch
            lib = managed.acquire()

        # Release session.lock before slow Gemini I/O while keeping the library
        # lease held so concurrent DELETE /papers cannot close it mid-flight.
        try:
            try:
                model = llm_factory() if llm_factory is not None else None
                answer = analyze(lib, scope, req.mode, query_text, history, model=model)
            except LibraryError:
                raise
            except ApiServiceError:
                raise
            except Exception as exc:
                raise map_provider_error(exc) from exc
        finally:
            managed.release()

        answer_dto = AnswerDTO(
            findings=[
                FindingDTO(
                    topic=f.topic,
                    statement=f.statement,
                    sources=[
                        CitationDTO(
                            name=s.name, page=s.page, quote=s.quote, passage=s.passage
                        )
                        for s in f.sources
                    ],
                )
                for f in answer.findings
            ],
            missing=list(answer.missing),
            rejected=answer.rejected,
        )
        turn = TurnDTO(mode=req.mode, question=query_text, answer=answer_dto)
        with session.lock:
            turn_count, persisted = _persist_if_current_locked(
                session,
                turn,
                expected_gen=expected_gen,
                expected_epoch=expected_epoch,
                max_turns=settings.max_turns_per_session,
            )
    return AnalyzeResponse(turn=turn, turn_count=turn_count, persisted=persisted)
