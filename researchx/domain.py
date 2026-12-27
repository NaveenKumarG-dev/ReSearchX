from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from langchain_core.documents import Document


class LibraryError(Exception):
    pass


@dataclass(frozen=True)
class Paper:
    id: str
    name: str
    pages: int
    skipped: tuple[int, ...]
    passages: int


class Embedder(Protocol):
    def embed(self, texts: list[str], *, batch_size: int) -> Iterable[np.ndarray]: ...
    def query_embed(self, texts: list[str]) -> Iterable[np.ndarray]: ...


class Store(Protocol):
    def insert(
        self, key: str, chunks: list[tuple[int, str]], vectors: Iterable[np.ndarray]
    ) -> None: ...
    def dense(
        self, scope: list[str], query: np.ndarray, limit: int
    ) -> Sequence[int]: ...
    def lexical(self, scope: list[str], query: str, limit: int) -> Sequence[int]: ...
    def fetch(self, ids: list[int]) -> dict[int, Document]: ...
    def close(self) -> None: ...
