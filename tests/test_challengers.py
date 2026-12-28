from types import SimpleNamespace

import pytest
from langchain_core.runnables import RunnableLambda

from evaluation.challenge import rewrite
from evaluation.cross import order
from evaluation.judge import grade
from evaluation.revision import Changes, revise


def test_rewrite_preserves_keywords_and_fallback():
    assert rewrite("Which dataset did they use on ABC-12?").startswith(
        "dataset use ABC-12"
    )
    assert rewrite("What is it?") == "What is it?"


def test_fusion_is_stable_and_complete():
    assert order([1, 4, 2]) == [1, 2, 0]
    assert order([1, 2], True) == [0, 1]
    assert order([1, 1, 1], True) == [0, 1, 2]
    assert order([0, 3, 1, 2], True)[0] == 1


def test_edit_mapping_and_numeric_support():
    class Fake:
        def with_structured_output(self, schema, **kwargs):
            return RunnableLambda(
                lambda _: Changes(
                    edits=[
                        {"index": 1, "statement": "Invented 15%"},
                        {"index": 0, "statement": "Kept"},
                    ]
                )
            )

    finding = {"statement": "old", "sources": [{"name": "A", "quote": "Original 25%."}]}
    assert revise(Fake(), "results", [finding, finding]) == {0: "Kept"}
    with pytest.raises(ValueError, match="Missing edits"):
        revise(Fake(), "results", [finding])


def test_grade_rejects_incomplete_judgment(tmp_path):
    case = SimpleNamespace(id="id", query="What?", answers=["Truth"])
    rows = {
        "baseline": {"answer": {"findings": [{"statement": "Claim", "sources": []}]}}
    }
    with pytest.raises(ValueError, match="one grade"):
        grade(
            case,
            rows,
            tmp_path / "output.json",
            "stub",
            RunnableLambda(lambda _: SimpleNamespace(grades=[])),
        )


def test_neural_preserves_tail_and_provenance():
    from researchx.neural import rerank

    docs = [
        SimpleNamespace(page_content=str(i), metadata={"page": i}) for i in range(40)
    ]
    model = SimpleNamespace(
        rerank=lambda q, texts, batch_size: [0, 4, 2, 1] + [0] * (len(texts) - 4)
    )
    results = rerank(model, "query", docs, depth=32)
    assert results[0] is docs[1]
    assert results[32:] == docs[32:]
    assert sorted(d.metadata["page"] for d in results) == list(range(40))
    for invalid in [[1], [float("nan")] * 32]:
        model.rerank = lambda *args, values=invalid, **kwargs: values
        with pytest.raises(ValueError, match="Invalid cross-encoder"):
            rerank(model, "query", docs, depth=32)


def test_z_fusion_allows_strong_candidate_promotion():
    from researchx.neural import z_fusion_order

    # Rank 7 (index 6) has a dramatically higher logit than ranks 0..5.
    logits = [0.0, 0.2, 0.1, -0.5, -0.3, -0.4, 9.5, -1.0]
    order = z_fusion_order(logits, alpha=0.75)
    assert order[0] == 6
    assert sorted(order) == list(range(len(logits)))
    with pytest.raises(ValueError, match="Invalid cross-encoder"):
        z_fusion_order([0.0, float("nan")])


def test_rerank_length_sorting_preserves_mapping():
    from researchx.neural import rerank

    docs = [
        SimpleNamespace(page_content="a" * 200, metadata={"id": "p", "page": 1}),
        SimpleNamespace(page_content="short", metadata={"id": "p", "page": 2}),
        SimpleNamespace(page_content="mid " * 15, metadata={"id": "p", "page": 3}),
    ]
    seen_texts = []

    def fake_rerank(query, texts, batch_size):
        seen_texts.extend(texts)
        # Assign highest score strictly to "short" (page 2).
        return [10.0 if t == "short" else 0.0 for t in texts]

    model = SimpleNamespace(rerank=fake_rerank)
    out = rerank(model, "q", docs)
    assert seen_texts[0] == "short"
    assert out[0].metadata["page"] == 2
    assert {d.metadata["page"] for d in out} == {1, 2, 3}
