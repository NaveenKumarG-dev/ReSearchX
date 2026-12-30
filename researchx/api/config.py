"""Environment-driven settings for the FastAPI backend.

Never exposes secret values (such as GEMINI_API_KEY) through public responses.
"""

import os
from dataclasses import dataclass

DEFAULT_MODEL = "gemini-3.1-flash-lite"


def _parse_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _parse_origins(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8000
    allowed_origins: tuple[str, ...] = ()
    session_ttl_seconds: int = 3600
    max_sessions: int = 64
    max_upload_bytes: int = 30 * 1024 * 1024
    max_upload_request_bytes: int = 64 * 1024 * 1024
    max_concurrent_uploads: int = 2
    max_files_per_upload: int = 20
    max_papers_per_session: int = 20
    max_turns_per_session: int = 20
    max_analysis_papers: int = 8
    max_question_chars: int = 1500
    gemini_model: str = DEFAULT_MODEL
    load_dotenv_on_start: bool = True

    @property
    def gemini_configured(self) -> bool:
        return bool((os.getenv("GEMINI_API_KEY") or "").strip())

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            host=(os.getenv("RESEARCHX_API_HOST") or "").strip() or "127.0.0.1",
            port=_parse_int("RESEARCHX_API_PORT", 8000, minimum=1),
            allowed_origins=_parse_origins(os.getenv("RESEARCHX_CORS_ORIGINS")),
            session_ttl_seconds=_parse_int(
                "RESEARCHX_SESSION_TTL_SECONDS", 3600, minimum=1
            ),
            max_sessions=_parse_int("RESEARCHX_MAX_SESSIONS", 64, minimum=1),
            gemini_model=(os.getenv("GEMINI_MODEL") or "").strip() or DEFAULT_MODEL,
        )
