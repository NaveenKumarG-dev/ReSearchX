"""Validated Pydantic v2 API contracts for ReSearchX."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

AnalysisMode = Literal["Ask", "Summarize", "Compare", "Research gaps"]
WorkspaceMode = Literal["Ask", "Search", "Summarize", "Compare", "Research gaps"]
RankingOption = Literal["MiniLM-L6", "MiniLM-L12", "Hybrid only"]


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadinessResponse(BaseModel):
    status: Literal["ready"] = "ready"
    active_sessions: int
    max_sessions: int
    gemini_configured: bool
    embed_cache_exists: bool
    rank_cache_exists: bool


class PublicConfigResponse(BaseModel):
    modes: list[WorkspaceMode]
    analysis_tasks: dict[str, str]
    ranking_options: list[RankingOption]
    max_upload_bytes: int
    max_upload_request_bytes: int
    max_files_per_upload: int
    max_papers_per_session: int
    max_analysis_papers: int
    max_turns_per_session: int
    max_question_chars: int
    gemini_configured: bool
    gemini_model: str


class PaperDTO(BaseModel):
    id: str
    name: str
    pages: int
    skipped: list[int]
    passages: int


class SessionResponse(BaseModel):
    session_id: str
    created_at: str
    expires_at: str


class SessionStateResponse(SessionResponse):
    paper_count: int
    selected_scope: list[str]
    turn_count: int


class PapersResponse(BaseModel):
    papers: list[PaperDTO]
    selected_scope: list[str]


class UploadFileResult(BaseModel):
    filename: str
    status: Literal["indexed", "duplicate", "error"]
    message: str
    paper: PaperDTO | None = None
    error_code: str | None = None


class UploadResponse(BaseModel):
    results: list[UploadFileResult]
    papers: list[PaperDTO]
    selected_scope: list[str]
    had_error: bool


class ScopeUpdateRequest(StrictRequest):
    paper_ids: list[str] = Field(default_factory=list)


class ScopeUpdateResponse(BaseModel):
    selected_scope: list[str]
    turns_cleared: bool


class PassageDTO(BaseModel):
    paper_id: str
    name: str
    page: int
    text: str
    score: float | None = None


class CitationDTO(BaseModel):
    name: str
    page: int
    quote: str
    passage: str


class FindingDTO(BaseModel):
    topic: str
    statement: str
    sources: list[CitationDTO]


class AnswerDTO(BaseModel):
    findings: list[FindingDTO]
    missing: list[str]
    rejected: int


class TurnDTO(BaseModel):
    mode: WorkspaceMode
    question: str
    results: list[PassageDTO] | None = None
    answer: AnswerDTO | None = None
    warning: str | None = None


class TurnsResponse(BaseModel):
    turns: list[TurnDTO]


class SearchRequest(StrictRequest):
    query: str = Field(..., max_length=1500)
    paper_ids: list[str] | None = None
    ranking: RankingOption = "MiniLM-L6"
    limit: int = Field(default=10, ge=1, le=32)


class SearchResponse(BaseModel):
    turn: TurnDTO
    turn_count: int
    warning: str | None = None
    persisted: bool = True


class AnalyzeRequest(StrictRequest):
    mode: AnalysisMode
    question: str = Field(default="", max_length=1500)
    paper_ids: list[str] | None = None


class AnalyzeResponse(BaseModel):
    turn: TurnDTO
    turn_count: int
    persisted: bool = True
