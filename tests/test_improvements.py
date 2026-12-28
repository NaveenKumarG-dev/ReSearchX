"""Regression tests for the scoped index and contextual ingestion."""

import numpy as np
import pytest
from test_library import Model

from researchx.chunking import Chunker, normalize_page
from researchx.domain import LibraryError
from researchx.embeddings import PrefixedEncoder
from researchx.lexical import ScopedBM25, tokenize
from researchx.library import Library
from researchx.storage import SQLiteStore


def test_scoped_bm25_isolates_idf_and_preserves_hyphens():
    bm = ScopedBM25()
    bm.add(
        "p1",
        [
            (1, "We fine-tune bi-GRU layers for sequence tagging."),
            (2, "Bi-directional attention helps."),
        ],
    )
    assert bm.search(["p1"], "hyperparameters of bi-GRU", 2)[0] == 1
    before = bm.search_scored(["p1"], "sequence tagging", 2)
    bm.add("p2", [(100 + i, "sequence tagging everywhere") for i in range(20)])
    assert before == bm.search_scored(["p1"], "sequence tagging", 2)
    assert tokenize("Which paper did the authors study?") == []


def test_scoped_bm25_reduces_short_stub_bias():
    bm = ScopedBM25()
    bm.add(
        "p",
        [
            (1, "We compare our baselines:"),
            (
                2,
                "We compare our model against strong baselines including BERT-base, RoBERTa-large, and DeBERTa on three independent evaluation benchmarks reporting both precision and macro F1 scores across runs.",
            ),
        ],
    )
    assert bm.search(["p"], "baselines BERT-base RoBERTa", 2)[0] == 2


def test_store_rollback_keeps_bm25_atomic():
    store = SQLiteStore()
    with pytest.raises(LibraryError):
        store.insert("x", [(1, "uniquequantumtoken")], [np.zeros(3)])
    assert store.lexical(["x"], "uniquequantumtoken", 5) == []
    store.close()


def test_commit_failure_reverts_both_indexes_and_allows_retry():
    class Broken(ScopedBM25):
        fail = True

        def commit(self, staged):
            super().commit(staged)
            if self.fail:
                raise ValueError("simulated commit failure")

    bm = Broken()
    store = SQLiteStore(bm25=bm)
    with pytest.raises(ValueError, match="simulated"):
        store.insert("x", [(1, "orphan evidence")], [[1, 0]])
    assert store.dimension is None
    assert store.fetch([1]) == {}
    assert store.lexical(["x"], "orphan", 1) == []
    bm.fail = False
    store.insert("x", [(1, "correct evidence")], [[1, 0, 0]])
    assert store.dimension == 3
    assert store.lexical(["x"], "orphan", 1) == []
    assert store.lexical(["x"], "correct", 1) == store.dense(["x"], [1, 0, 0], 1) == [1]
    store.close()


def test_unicode_tokens_and_duplicate_scope():
    bm = ScopedBM25()
    bm.add("p", [(1, "β R 数据"), (2, "α C 模型")])
    for query in ("β", "R", "数据"):
        assert bm.search(["p"], query, 2) == [1]
        assert bm.search_scored(["p", "p"], query, 2) == bm.search_scored(
            ["p"], query, 2
        )


def test_prefixed_encoder_preserves_order_and_normalizes():
    class Dummy:
        def embed(self, texts, batch_size):
            assert texts == ["D: tiny", "D: medium body", "D: long passage text"]
            return [np.array([len(t), 3, 4]) for t in texts]

        def query_embed(self, texts):
            assert texts == ["Q: test"]
            return [np.array([3, 4])]

    enc = PrefixedEncoder(Dummy(), "Q: ", "D: ")
    vecs = enc.embed(["long passage text", "tiny", "medium body"])
    assert all(np.isclose(np.linalg.norm(v), 1) for v in vecs)
    assert vecs[0][0] > vecs[2][0] > vecs[1][0]
    assert np.isclose(np.linalg.norm(enc.query_embed(["test"])[0]), 1)


def test_chunker_normalizes_ligatures_and_detects_headings():
    raw = "1. Introduction\nWe study ef\ufb01cient multi-\ncolumn parsing.\u00ad"
    assert "efficient multicolumn" in normalize_page(raw)
    chunks, index, skipped = Chunker().split_with_context([raw])
    assert skipped == ()
    assert index[0] == "[1. Introduction] " + chunks[0][1]


def test_heading_change_mid_page_and_continuation():
    pages = [
        "Introduction\nText\nText\nText\nResults\nMain observation",
        "Additional analysis",
    ]
    chunks, index, _ = Chunker().split_with_context(pages)
    assert [page for page, _ in chunks] == [1, 1, 2]
    assert index[0].startswith("[Introduction] ") and "Results" not in index[0]
    assert index[1].startswith("[Results] ")
    assert index[2] == "[Results] Additional analysis"
    assert all("[" not in body for _, body in chunks)


def test_explicit_metadata_is_searchable_but_not_citable():
    lib = Library(Model())
    lib.add_pages("a", "A", ["first", "second"], sections=["Overview", "Calibration"])
    doc = lib.search(["Calibration"], ["a"])[0]
    assert doc.metadata["page"] == 2
    assert doc.page_content == "second"
    lib.close()


def test_bm25_scalability_10k_passages():
    bm = ScopedBM25()
    scope = [f"paper{p}" for p in range(20)]
    for p, key in enumerate(scope):
        bm.add(
            key,
            [
                (
                    p * 1000 + i,
                    f"Experiment {i} evaluates transformer model on dataset bench{i % 10} with F1 score.",
                )
                for i in range(500)
            ],
        )
    hits = bm.search(scope, "transformer benchmark bench3 F1 score", 80)
    assert len(set(hits)) == 80
