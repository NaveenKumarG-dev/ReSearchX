"""SQLite + scoped BM25 adapter. Embedding dimensions inferred on first write."""

import sqlite3

import numpy as np
import sqlite_vec
from langchain_core.documents import Document

from .domain import LibraryError
from .lexical import ScopedBM25


def vector(values, dimension):
    array = np.asarray(values, dtype=np.float32)
    if (
        array.ndim != 1
        or (dimension and array.size != dimension)
        or not np.isfinite(array).all()
        or not array.any()
    ):
        raise LibraryError("Invalid embedding. Check the local model.")
    return array.tobytes()


class SQLiteStore:
    def __init__(self, *, bm25: ScopedBM25 | None = None):
        self.dimension = None
        self.bm25 = bm25 if bm25 is not None else ScopedBM25()
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.enable_load_extension(True)
        try:
            sqlite_vec.load(self.db)
        finally:
            self.db.enable_load_extension(False)
        self.db.executescript("""
            CREATE TABLE passages(paper TEXT, page INTEGER, body TEXT, embedding BLOB);
            CREATE INDEX scope ON passages(paper);
        """)

    def insert(self, key, chunks, vectors):
        self.insert_contextual(key, chunks, vectors, index_texts=None)

    def insert_contextual(self, key, chunks, vectors, *, index_texts):
        if index_texts is not None and len(index_texts) != len(chunks):
            raise ValueError("index_texts length must match chunks length")
        dimension = self.dimension
        bm25_entries: list[tuple[int, str]] = []
        staged = None
        try:
            with self.db:
                for idx, ((page, body), embedding) in enumerate(
                    zip(chunks, vectors, strict=True)
                ):
                    blob = vector(embedding, dimension)
                    dimension = len(blob) // 4
                    row = self.db.execute(
                        "INSERT INTO passages VALUES (?,?,?,?)", (key, page, body, blob)
                    ).lastrowid
                    lex_body = index_texts[idx] if index_texts is not None else body
                    bm25_entries.append((row, lex_body))
                if not bm25_entries:
                    return
                staged = self.bm25.stage(key, bm25_entries)
                self.bm25.commit(staged)
        except BaseException:
            if staged is not None:
                self.bm25.rollback(staged)
            raise
        self.dimension = dimension

    def dense(self, scope, query, limit):
        marks = ",".join("?" for _ in scope)
        rows = self.db.execute(
            f"""SELECT rowid FROM passages WHERE paper IN ({marks})
            ORDER BY vec_distance_cosine(embedding,?),rowid LIMIT ?""",
            (*scope, vector(query, self.dimension), limit),
        )
        return [row[0] for row in rows]

    def lexical(self, scope, query, limit):
        return self.bm25.search(scope, query, limit)

    def fetch(self, ids):
        result = {}
        for offset in range(0, len(ids), 500):
            batch = ids[offset : offset + 500]
            marks = ",".join("?" for _ in batch)
            for idx, key, page, text in self.db.execute(
                f"SELECT rowid,paper,page,body FROM passages WHERE rowid IN ({marks})",
                batch,
            ):
                result[idx] = Document(
                    page_content=text, metadata={"id": key, "page": page}
                )
        return result

    def close(self):
        self.db.close()
