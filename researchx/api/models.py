"""Thread-safe lazy registry for shared read-only embedding and reranking models."""

from collections.abc import Callable
from threading import Lock
from typing import Any

from researchx.embeddings import encoder
from researchx.neural import L6, L12, cross_model

ALLOWED_RERANKERS = frozenset({L6, L12})


class ModelRegistry:
    """Caches model instances across sessions without coupling to Streamlit."""

    def __init__(
        self,
        *,
        embed_factory: Callable[[], Any] = encoder,
        rank_factory: Callable[[str], Any] = cross_model,
    ):
        self._embed_factory = embed_factory
        self._rank_factory = rank_factory
        self._lock = Lock()
        self._embedder: Any = None
        self._rerankers: dict[str, Any] = {}

    def embedder(self) -> Any:
        if self._embedder is not None:
            return self._embedder
        with self._lock:
            if self._embedder is None:
                self._embedder = self._embed_factory()
            return self._embedder

    def reranker(self, name: str) -> Any:
        if name not in ALLOWED_RERANKERS:
            raise ValueError(f"Unsupported reranker model: {name}")
        cached = self._rerankers.get(name)
        if cached is not None:
            return cached
        with self._lock:
            if name not in self._rerankers:
                self._rerankers[name] = self._rank_factory(name)
            return self._rerankers[name]
