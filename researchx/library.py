"""Atomic, session-scoped PDF ingestion and hybrid passage retrieval."""

import hashlib
import re
import sqlite3
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import RLock

import numpy as np
import sqlite_vec
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


class LibraryError(Exception):
    pass


@dataclass(frozen=True)
class Paper:
    id: str
    name: str
    pages: int
    skipped: tuple[int, ...]
    passages: int


def encoder():
    from fastembed import TextEmbedding

    return TextEmbedding(
        "BAAI/bge-small-en-v1.5",
        cache_dir=".cache/embed",
        threads=4,
        local_files_only=any(
            Path(".cache/embed").glob(
                "models--Qdrant--bge-small-en-v1.5-onnx-Q/snapshots/*/*.onnx"
            )
        ),
    )


def extract(data: bytes):
    if len(data) > 30 * 1024**2 or b"%PDF-" not in data[:1024]:
        raise LibraryError("Choose a PDF of up to 30 MB.")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1050, chunk_overlap=160, separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = []
    skipped = []
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise LibraryError("Unlock the PDF before importing.")
        if len(reader.pages) > 300:
            raise LibraryError("Split this PDF into files of at most 300 pages.")
        for number, page in enumerate(reader.pages, 1):
            raw = page.extract_text() or ""
            clean = re.sub(r"(?<=\w)-\n(?=[a-z])", "", raw)
            clean = re.sub(r"[^\S\n]+", " ", clean).strip()
            if not clean:
                skipped.append(number)
            chunks.extend(
                (number, " ".join(c.split())) for c in splitter.split_text(clean)
            )
            if len(chunks) > 1500:
                raise LibraryError("Too much text. Split the PDF and try again.")
    except LibraryError:
        raise
    except Exception as exc:
        raise LibraryError("PDF parsing failed. Try exporting a fresh PDF.") from exc
    if not chunks:
        raise LibraryError("No readable text. Run OCR before importing scanned pages.")
    return chunks, len(reader.pages), tuple(skipped)


def vector(values):
    array = np.asarray(values, dtype=np.float32)
    if array.shape != (384,) or not np.isfinite(array).all() or not array.any():
        raise LibraryError("Invalid embedding. Check the local model.")
    return array.tobytes()


class Library:
    def __init__(self, model):
        self.model = model
        self.lock = RLock()
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.enable_load_extension(True)
        try:
            sqlite_vec.load(self.db)
        finally:
            self.db.enable_load_extension(False)
        self.db.executescript("""
            CREATE TABLE passages(paper TEXT, page INTEGER, body TEXT, embedding BLOB);
            CREATE INDEX scope ON passages(paper);
            CREATE VIRTUAL TABLE words USING fts5(body, tokenize='porter unicode61');
        """)
        self.papers: dict[str, Paper] = {}

    def add(self, name: str, data: bytes) -> Paper:
        key = hashlib.sha256(data).hexdigest()
        with self.lock:
            if key in self.papers:
                return self.papers[key]
            if len(self.papers) >= 20:
                raise LibraryError(
                    "The library holds 20 papers. Start a new library to continue."
                )
            chunks, total, skipped = extract(data)
            if any(p.name == name for p in self.papers.values()):
                name = f"{name} ({key[:8]})"
            with self.db:
                embeddings = self.model.embed(
                    [body for _, body in chunks], batch_size=32
                )
                for (page, body), embedding in zip(chunks, embeddings, strict=True):
                    row = self.db.execute(
                        "INSERT INTO passages VALUES (?,?,?,?)",
                        (key, page, body, vector(embedding)),
                    ).lastrowid
                    self.db.execute(
                        "INSERT INTO words(rowid,body) VALUES (?,?)", (row, body)
                    )
            paper = Paper(key, name, total, skipped, len(chunks))
            self.papers[key] = paper
            return paper

    def search(
        self, queries: list[str], scope: list[str], limit=10, balanced=False
    ) -> list[Document]:
        """Fuse ranks across retrieval channels and subquestions, then diversify by page."""
        if not scope or not queries or not all(k in self.papers for k in scope):
            raise LibraryError("Select papers and enter a question.")
        with self.lock:
            groups = [[key] for key in scope] if balanced else [scope]
            scores = {}
            anchors = set()
            for query, embedding in zip(
                queries, self.model.query_embed(queries), strict=True
            ):
                terms = [
                    w
                    for w in re.findall(r"\w+", query.lower())
                    if w
                    not in [
                        "a",
                        "an",
                        "of",
                        "in",
                        "and",
                        "or",
                        "to",
                        "the",
                        "how",
                        "does",
                        "was",
                        "were",
                        "for",
                        "is",
                        "what",
                        "are",
                        "on",
                        "with",
                    ]
                ]
                match = " OR ".join(f'"{w}"' for w in dict.fromkeys(terms[:48]))
                for group in groups:
                    marks = ",".join("?" for _ in group)
                    dense = self.db.execute(
                        f"""SELECT rowid FROM passages WHERE paper IN ({marks})
                        ORDER BY vec_distance_cosine(embedding,?),rowid LIMIT 40""",
                        (*group, vector(embedding)),
                    )
                    lexical = (
                        self.db.execute(
                            f"""SELECT words.rowid FROM words JOIN passages p
                        ON words.rowid=p.rowid WHERE words MATCH ? AND p.paper IN ({marks})
                        ORDER BY rank LIMIT 40""",
                            (match, *group),
                        )
                        if match
                        else []
                    )
                    local = {}
                    for rows in (dense, lexical):
                        for rank, (idx,) in enumerate(rows, 1):
                            local[idx] = local.get(idx, 0) + 1 / (20 + rank)
                    # Reserve the best passage for each facet in each paper.
                    if local and balanced:
                        anchors.add(max(local, key=local.get))
                    for idx, score in local.items():
                        scores[idx] = scores.get(idx, 0) + score
            ranked = []
            seen = set()
            for idx in sorted(scores, key=scores.get, reverse=True):
                key, page, body = self.db.execute(
                    "SELECT paper,page,body FROM passages WHERE rowid=?", (idx,)
                ).fetchone()
                # Penalize repetition without burying a strong same-page match.
                priority = (
                    idx not in anchors,
                    -scores[idx] * (0.8 if (key, page) in seen else 1),
                )
                seen.add((key, page))
                ranked.append(
                    (
                        priority,
                        Document(
                            page_content=body,
                            metadata={
                                "id": key,
                                "name": self.papers[key].name,
                                "page": page,
                                "score": scores[idx],
                            },
                        ),
                    )
                )
            docs = [doc for _, doc in sorted(ranked, key=lambda item: item[0])]
            if balanced:
                buckets = [
                    [doc for doc in docs if doc.metadata["id"] == key] for key in scope
                ]
                docs = [b[i] for i in range(limit) for b in buckets if i < len(b)]
            return docs[:limit]
