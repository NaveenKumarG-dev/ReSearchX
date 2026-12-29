"""Isolated in-memory session store with TTL eviction, cap, and per-session locking."""

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from threading import Lock
from uuid import UUID, uuid4

from researchx.library import Library

from .errors import ApiServiceError
from .schemas import SessionResponse, TurnDTO


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat()


def validate_session_id(session_id: str) -> str:
    """Validate that session IDs are canonical UUID strings."""
    try:
        parsed = UUID(session_id)
    except ValueError as exc:
        raise ApiServiceError(
            400, "INVALID_SESSION_ID", "Invalid session identifier format."
        ) from exc
    return str(parsed)


@dataclass
class SessionData:
    session_id: str
    created_at: datetime
    last_accessed: datetime
    lock: Lock = field(default_factory=Lock)
    library: Library | None = None
    selected_scope: list[str] = field(default_factory=list)
    turns: list[TurnDTO] = field(default_factory=list)
    closed: bool = False

    def to_response(self, ttl_seconds: int) -> SessionResponse:
        return SessionResponse(
            session_id=self.session_id,
            created_at=_iso(self.created_at),
            expires_at=_iso(self.last_accessed + timedelta(seconds=ttl_seconds)),
        )

    def close(self) -> None:
        with self.lock:
            self.closed = True
            lib = self.library
            self.library = None
            self.selected_scope = []
            self.turns = []
        if lib is not None:
            lib.close()


class SessionManager:
    def __init__(self, *, ttl_seconds: int = 3600, max_sessions: int = 64):
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self._lock = Lock()
        self._sessions: dict[str, SessionData] = {}

    def _evict_expired_locked(self, now: datetime) -> list[SessionData]:
        cutoff = now - timedelta(seconds=self.ttl_seconds)
        expired_ids = [
            sid for sid, sess in self._sessions.items() if sess.last_accessed < cutoff
        ]
        return [self._sessions.pop(sid) for sid in expired_ids]

    def create(self) -> SessionData:
        now = datetime.now(UTC)
        to_close: list[SessionData] = []
        with self._lock:
            to_close.extend(self._evict_expired_locked(now))
            while len(self._sessions) >= self.max_sessions:
                oldest_id = min(
                    self._sessions, key=lambda sid: self._sessions[sid].last_accessed
                )
                to_close.append(self._sessions.pop(oldest_id))
            sid = str(uuid4())
            session = SessionData(session_id=sid, created_at=now, last_accessed=now)
            self._sessions[sid] = session
        for victim in to_close:
            victim.close()
        return session

    def get(self, session_id: str, header_session_id: str | None = None) -> SessionData:
        sid = validate_session_id(session_id)
        if header_session_id is not None:
            hdr_sid = validate_session_id(header_session_id)
            if hdr_sid != sid:
                raise ApiServiceError(
                    400,
                    "SESSION_MISMATCH",
                    "X-Session-Id header does not match route session ID.",
                )
        now = datetime.now(UTC)
        to_close: list[SessionData] = []
        with self._lock:
            to_close.extend(self._evict_expired_locked(now))
            session = self._sessions.get(sid)
            if session is not None:
                session.last_accessed = now
        for victim in to_close:
            victim.close()
        if session is None:
            raise ApiServiceError(
                404, "SESSION_NOT_FOUND", "Session was not found or has expired."
            )
        return session

    def delete(self, session_id: str) -> None:
        sid = validate_session_id(session_id)
        with self._lock:
            session = self._sessions.pop(sid, None)
        if session is None:
            raise ApiServiceError(
                404, "SESSION_NOT_FOUND", "Session was not found or has expired."
            )
        session.close()

    def count(self) -> int:
        now = datetime.now(UTC)
        with self._lock:
            to_close = self._evict_expired_locked(now)
            total = len(self._sessions)
        for victim in to_close:
            victim.close()
        return total

    def close_all(self) -> None:
        with self._lock:
            victims = list(self._sessions.values())
            self._sessions.clear()
        for victim in victims:
            victim.close()
