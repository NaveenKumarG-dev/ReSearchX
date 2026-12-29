"""Exact scoped BM25 lexical index for academic papers.

Document frequencies and average length use only papers in scope.
The default b=0.2 reduces length normalization for short captions.
Preserves compound hyphenated technical terms (e.g., ``bi-GRU``, ``F1-score``)
alongside their non-stopword sub-tokens.
"""

import math
import re
from collections import Counter

from py_rust_stemmers import SnowballStemmer

ACADEMIC_STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "then",
        "else",
        "when",
        "where",
        "why",
        "how",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "am",
        "do",
        "does",
        "did",
        "doing",
        "done",
        "have",
        "has",
        "had",
        "having",
        "can",
        "could",
        "would",
        "should",
        "will",
        "shall",
        "may",
        "might",
        "must",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "by",
        "from",
        "as",
        "into",
        "onto",
        "upon",
        "about",
        "over",
        "under",
        "between",
        "through",
        "during",
        "before",
        "after",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "they",
        "them",
        "their",
        "theirs",
        "we",
        "our",
        "ours",
        "he",
        "him",
        "his",
        "she",
        "her",
        "hers",
        "you",
        "your",
        "yours",
        "there",
        "here",
        "also",
        "very",
        "such",
        "just",
        "own",
        "same",
        "so",
        "than",
        "too",
        "paper",
        "papers",
        "author",
        "authors",
        "study",
        "studies",
        "work",
        "works",
        "article",
    ]
)

_TOKEN_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*")
_STEMMER = SnowballStemmer("english")


def tokenize(text: str, stop: frozenset[str] = ACADEMIC_STOP) -> list[str]:
    """Tokenize academic text, keeping compound hyphenated terms and sub-tokens."""
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if "-" in tok:
            if tok not in stop:
                tokens.append(tok)
            for part in tok.split("-"):
                if part not in stop:
                    tokens.append(_STEMMER.stem_word(part))
        elif tok not in stop:
            tokens.append(_STEMMER.stem_word(tok))
    return tokens


class ScopedBM25:
    """In-memory inverted index computing exact BM25 strictly over the active scope."""

    def __init__(
        self, k1: float = 1.2, b: float = 0.2, stop: frozenset[str] = ACADEMIC_STOP
    ):
        self.k1 = k1
        self.b = b
        self.stop = stop
        self._postings: dict[str, dict[int, int]] = {}
        self._doc_len: dict[int, int] = {}
        self._doc_paper: dict[int, str] = {}
        self._paper_docs: dict[str, list[int]] = {}

    def stage(self, key: str, entries: list[tuple[int, str]]) -> dict:
        """Prepare index updates without mutating live state (for atomic commits)."""
        if key in self._paper_docs:
            raise ValueError("Paper already indexed")
        postings: dict[str, list[tuple[int, int]]] = {}
        doc_len: dict[int, int] = {}
        doc_ids: list[int] = []
        for doc_id, text in entries:
            counts = Counter(tokenize(text, self.stop))
            doc_len[doc_id] = sum(counts.values())
            doc_ids.append(doc_id)
            for term, tf in counts.items():
                postings.setdefault(term, []).append((doc_id, tf))
        return {
            "key": key,
            "doc_ids": doc_ids,
            "doc_len": doc_len,
            "postings": postings,
        }

    def commit(self, staged: dict) -> None:
        key = staged["key"]
        self._paper_docs[key] = staged["doc_ids"]
        for doc_id, length in staged["doc_len"].items():
            self._doc_len[doc_id] = length
            self._doc_paper[doc_id] = key
        for term, pairs in staged["postings"].items():
            bucket = self._postings.setdefault(term, {})
            for doc_id, tf in pairs:
                bucket[doc_id] = tf

    def rollback(self, staged: dict) -> None:
        """Undo even a partial commit. Row IDs come from fresh SQLite inserts."""
        self._paper_docs.pop(staged["key"], None)
        for row in staged["doc_ids"]:
            self._doc_len.pop(row, None)
            self._doc_paper.pop(row, None)
        for term, pairs in staged["postings"].items():
            bucket = self._postings.get(term, {})
            for row, _ in pairs:
                bucket.pop(row, None)
            if not bucket:
                self._postings.pop(term, None)

    def add(self, key: str, entries: list[tuple[int, str]]) -> None:
        self.commit(self.stage(key, entries))

    def search_scored(
        self, scope: list[str], query: str, limit: int
    ) -> list[tuple[int, float]]:
        qterms = list(dict.fromkeys(tokenize(query, self.stop)))[:48]
        if not qterms or not scope:
            return []
        scope_set = set(scope)
        scoped_ids = [
            doc_id
            for key in dict.fromkeys(scope)
            for doc_id in self._paper_docs.get(key, ())
        ]
        n_docs = len(scoped_ids)
        if not n_docs:
            return []
        avgdl = sum(self._doc_len[i] for i in scoped_ids) / n_docs or 1.0
        k1 = self.k1
        b = self.b
        scores: dict[int, float] = {}
        for term in qterms:
            bucket = self._postings.get(term)
            if not bucket:
                continue
            hits = [
                (doc_id, tf)
                for doc_id, tf in bucket.items()
                if self._doc_paper.get(doc_id) in scope_set
            ]
            if not hits:
                continue
            df = len(hits)
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for doc_id, tf in hits:
                dl = self._doc_len[doc_id]
                denom = tf + k1 * (1.0 - b + b * dl / avgdl)
                scores[doc_id] = (
                    scores.get(doc_id, 0.0) + idf * (tf * (k1 + 1.0)) / denom
                )
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:limit]

    def search(self, scope: list[str], query: str, limit: int) -> list[int]:
        return [doc_id for doc_id, _ in self.search_scored(scope, query, limit)]
