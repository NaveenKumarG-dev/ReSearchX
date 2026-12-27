import numpy as np
import pytest
from test_library import Model, pdf

from evaluation.summary import context, interval
from researchx.chunking import Chunker
from researchx.library import Library, LibraryError
from researchx.pdf import read_pdf
from researchx.retrieval import Retrieval
from researchx.storage import SQLiteStore


def test_pdf_and_chunks():
    pages = read_pdf(pdf("First", "", "Third"))
    chunks, skipped = Chunker().split(pages)
    assert chunks == [(1, "First"), (3, "Third")]
    assert skipped == (2,)
    with pytest.raises(ValueError):
        Chunker(10, 10).split(["abc"])
    chunks, _ = Chunker(30, 5).split(
        ["One two three four five six seven eight nine ten.", "X"]
    )
    assert len(chunks) > 2
    assert max(len(body) for _, body in chunks) <= 30


def test_store_dimension_rollback():
    store = SQLiteStore()
    with pytest.raises(LibraryError):
        store.insert("x", [(1, "good"), (2, "bad")], [np.ones(3), np.zeros(3)])
    store.insert("y", [(1, "usable")], [np.ones(2)])
    assert store.lexical(["x"], "good", 5) == []
    assert store.dimension == 2
    with pytest.raises(LibraryError):
        store.dense(["y"], np.ones(3), 1)
    store.close()


def test_lexical_without_query_embedding():
    model = Model()
    model.query_embed = lambda _: pytest.fail("should not call neural encoder")
    lib = Library(
        model,
        reader=lambda _: ["Reference", "New benchmark"],
        retriever=Retrieval(dense_weight=0),
    )
    key = lib.add("example", b"test").id
    assert lib.search(["benchmark"], [key])[0].metadata["page"] == 2
    assert not lib.search(["the"], [key])
    lib.close()


def test_context_and_paired_intervals():
    assert context({"pages": [2, 2, 3, 4], "gold": [2, 5]}) == (0.25, 0.5)
    scores = [{"qid": "q", "group": 0, "ndcg10": 0.8}]
    assert interval(scores, scores) == [0, 0]


def test_percentage_guard():
    from researchx.schemas import Answer, Citation, Finding
    from researchx.verification import guard_percentages, percentages_supported

    assert not percentages_supported("Gain of 12%", ["Gain of INLINEFORM12."])
    assert not percentages_supported("Up 14 percent", ["Down 14 points."])
    assert percentages_supported("Scored 83.0%", ["Scored 83 percent on evaluation."])
    f = Finding(
        "Result", "Accuracy is 14%", (Citation("A", 1, "INLINEFORM14", "INLINEFORM14"),)
    )
    assert guard_percentages(Answer([f], [], 1), ["A"]) == Answer([], ["A"], 2)
