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
