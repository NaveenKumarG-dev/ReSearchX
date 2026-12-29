"""Isolated in-memory session store with TTL eviction, cap, and safe library retirement."""

from collections.abc import Iterator
from contextlib import contextmanager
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
class ManagedLibrary:
    """Reference-counted wrapper preventing use-after-close during concurrent clears.

    Callers hold a lease via ``lease()`` for the entire duration of an operation
    that may access the underlying ``Library``. ``retire()`` marks the instance
    retired and closes it immediately only when zero leases remain; otherwise the
    last exiting lease closes it once.
    """

    library: Library
    generation: int
    _lock: Lock = field(default_factory=Lock, repr=False)
    _refs: int = field(default=0, repr=False)
    _retired: bool = field(default=False, repr=False)
    _closed: bool = field(default=False, repr=False)

    def acquire(self) -> Library:
        """Increment lease count while caller holds ``session.lock``."""
        with self._lock:
            if self._retired or self._closed:
                raise ApiServiceError(
                    400, "NO_PAPERS", "Index at least one paper first."
                )
            self._refs += 1
            return self.library

    def release(self) -> None:
        """Decrement lease count; close library once if retired and now idle."""
        lib_to_close = None
        with self._lock:
            self._refs -= 1
            if self._refs == 0 and self._retired and not self._closed:
                self._closed = True
                lib_to_close = self.library
        if lib_to_close is not None:
            lib_to_close.close()

    @contextmanager
    def lease(self) -> Iterator[Library]:
        lib = self.acquire()
        try:
            yield lib
        finally:
            self.release()

    def retire(self) -> None:
        """Retire without blocking active leases; close now if idle."""
        lib_to_close = None
        with self._lock:
            self._retired = True
            if self._refs == 0 and not self._closed:
                self._closed = True
                lib_to_close = self.library
        if lib_to_close is not None:
            lib_to_close.close()

    def force_close(self) -> None:
        """Blocking close used only during graceful process shutdown."""
        lib_to_close = None
        with self._lock:
            self._retired = True
            if not self._closed:
                self._closed = True
                lib_to_close = self.library
        if lib_to_close is not None:
            lib_to_close.close()


@dataclass
class SessionData:
    session_id: str
    created_at: datetime
    last_accessed: datetime
    lock: Lock = field(default_factory=Lock)
    _meta_lock: Lock = field(default_factory=Lock, repr=False)
    _in_use: int = field(default=0, repr=False)
    managed_library: ManagedLibrary | None = None
    library_generation: int = 0
    scope_epoch: int = 0
    selected_scope: list[str] = field(default_factory=list)
    turns: list[TurnDTO] = field(default_factory=list)
    closed: bool = False

    @property
    def library(self) -> Library | None:
        return self.managed_library.library if self.managed_library else None

    def to_response(self, ttl_seconds: int) -> SessionResponse:
        with self._meta_lock:
            created = self.created_at
            last = self.last_accessed
        return SessionResponse(
            session_id=self.session_id,
            created_at=_iso(created),
            expires_at=_iso(last + timedelta(seconds=ttl_seconds)),
        )

    def touch(self, now: datetime) -> None:
        with self._meta_lock:
            self.last_accessed = now

    def is_expired(self, cutoff: datetime) -> bool:
        with self._meta_lock:
            return self.last_accessed < cutoff

    def _detach_library_if_idle(self) -> ManagedLibrary | None:
        if self._in_use != 0 or not self.closed:
            return None
        if not self.lock.acquire(blocking=False):
            return None
        try:
            managed = self.managed_library
            self.managed_library = None
            self.selected_scope = []
            self.turns = []
            self.library_generation += 1
            self.scope_epoch += 1
            return managed
        finally:
            self.lock.release()

    @contextmanager
    def operation(self) -> Iterator[None]:
        """Track an active worker operation and retire deferred library on exit."""
        with self._meta_lock:
            if self.closed:
                raise ApiServiceError(
                    404, "SESSION_NOT_FOUND", "Session was not found or has expired."
                )
            self._in_use += 1
        try:
            yield
        finally:
            managed_to_retire = None
            with self._meta_lock:
                self._in_use -= 1
                managed_to_retire = self._detach_library_if_idle()
            if managed_to_retire is not None:
                managed_to_retire.retire()

    def request_close(self) -> None:
        """Mark session closed and retire library without blocking active workers."""
        managed_to_retire = None
        with self._meta_lock:
            self.closed = True
            managed_to_retire = self._detach_library_if_idle()
        if managed_to_retire is not None:
            managed_to_retire.retire()

    def close(self) -> None:
        """Blocking close used during graceful process shutdown."""
        with self._meta_lock:
            self.closed = True
        with self.lock:
            managed = self.managed_library
            self.managed_library = None
            self.selected_scope = []
            self.turns = []
            self.library_generation += 1
            self.scope_epoch += 1
        if managed is not None:
            managed.force_close()


class SessionManager:
    def __init__(self, *, ttl_seconds: int = 3600, max_sessions: int = 64):
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self._lock = Lock()
        self._sessions: dict[str, SessionData] = {}

    def _evict_expired_locked(self, now: datetime) -> list[SessionData]:
        cutoff = now - timedelta(seconds=self.ttl_seconds)
        expired_ids = [
            sid for sid, sess in self._sessions.items() if sess.is_expired(cutoff)
        ]
        return [self._sessions.pop(sid) for sid in expired_ids]

    def _last_accessed(self, sid: str) -> datetime:
        with self._sessions[sid]._meta_lock:
            return self._sessions[sid].last_accessed

    def _validate_match(self, session_id: str, header_session_id: str | None) -> str:
        sid = validate_session_id(session_id)
        if header_session_id is not None:
            hdr_sid = validate_session_id(header_session_id)
            if hdr_sid != sid:
                raise ApiServiceError(
                    400,
                    "SESSION_MISMATCH",
                    "X-Session-Id header does not match route session ID.",
                )
        return sid

    def create(self) -> SessionData:
        now = datetime.now(UTC)
        to_close: list[SessionData] = []
        with self._lock:
            to_close.extend(self._evict_expired_locked(now))
            while len(self._sessions) >= self.max_sessions:
                oldest_id = min(self._sessions, key=self._last_accessed)
                to_close.append(self._sessions.pop(oldest_id))
            sid = str(uuid4())
            session = SessionData(session_id=sid, created_at=now, last_accessed=now)
            self._sessions[sid] = session
        for victim in to_close:
            victim.request_close()
        return session

    def get(self, session_id: str, header_session_id: str | None = None) -> SessionData:
        sid = self._validate_match(session_id, header_session_id)
        now = datetime.now(UTC)
        to_close: list[SessionData] = []
        with self._lock:
            to_close.extend(self._evict_expired_locked(now))
            session = self._sessions.get(sid)
            if session is not None:
                session.touch(now)
        for victim in to_close:
            victim.request_close()
        if session is None:
            raise ApiServiceError(
                404, "SESSION_NOT_FOUND", "Session was not found or has expired."
            )
        return session

    def delete(self, session_id: str, header_session_id: str | None = None) -> None:
        sid = self._validate_match(session_id, header_session_id)
        with self._lock:
            session = self._sessions.pop(sid, None)
        if session is None:
            raise ApiServiceError(
                404, "SESSION_NOT_FOUND", "Session was not found or has expired."
            )
        session.request_close()

    def count(self) -> int:
        now = datetime.now(UTC)
        with self._lock:
            to_close = self._evict_expired_locked(now)
            total = len(self._sessions)
        for victim in to_close:
            victim.request_close()
        return total

    def close_all(self) -> None:
        with self._lock:
            victims = list(self._sessions.values())
            self._sessions.clear()
        for victim in victims:
            victim.close()
