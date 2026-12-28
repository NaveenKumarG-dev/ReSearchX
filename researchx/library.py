"""Session boundary for imports and scoped searches."""

import hashlib
from threading import RLock

from .chunking import Chunker
from .domain import Embedder, LibraryError, Paper, Store
from .embeddings import encoder
from .ingestion import index_paper
from .pdf import read_pdf
from .retrieval import Retrieval
from .storage import SQLiteStore

__all__ = ["Library", "LibraryError", "encoder"]


class Library:
    def __init__(
        self,
        model: Embedder,
        *,
        chunker=None,
        store: Store | None = None,
        retriever=None,
        reader=read_pdf,
    ):
        self.model = model
        self.store = store if store is not None else SQLiteStore()
        self.retriever = retriever or Retrieval()
        self.chunker = chunker or Chunker()
        self.reader = reader
        self.lock = RLock()
        self.papers: dict[str, Paper] = {}

    def add(self, name: str, data: bytes) -> Paper:
        key = hashlib.sha256(data).hexdigest()
        with self.lock:
            if key in self.papers:
                return self.papers[key]
            return self.add_pages(key, name, self.reader(data))

    def add_pages(
        self,
        key: str,
        name: str,
        pages: list[str],
        *,
        sections: list[str] | None = None,
        detect_headings: bool = False,
    ) -> Paper:
        with self.lock:
            return index_paper(
                key,
                name,
                pages,
                self.papers,
                self.chunker,
                self.model,
                self.store,
                sections=sections,
                detect_headings=detect_headings,
            )

    def search(self, queries: list[str], scope: list[str], limit=10, balanced=False):
        with self.lock:
            if not scope or not queries or not all(k in self.papers for k in scope):
                raise LibraryError("Select papers and enter a question.")
            docs = self.retriever.search(
                self.store, self.model, queries, scope, limit, balanced
            )
            for doc in docs:
                doc.metadata["name"] = self.papers[doc.metadata["id"]].name
            return docs

    def close(self):
        with self.lock:
            self.store.close()
