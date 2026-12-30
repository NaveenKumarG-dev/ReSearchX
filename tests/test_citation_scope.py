import pytest
from langchain_core.documents import Document

from researchx.planning import FACETS, plan_search
from researchx.schemas import Claim, Draft, Plan, Review
from researchx.verification import verify


@pytest.mark.parametrize(
    "mode, sources, accepted",
    [
        ("Compare", [1], False),
        ("Compare", [1, 2], False),
        ("Compare", [1, 3], True),
        ("Summarize", [1, 3], False),
        ("Summarize", [1, 2], True),
        ("Ask", [1], True),
    ],
)
def test_source_scope(monkeypatch, mode, sources, accepted):
    docs = [
        Document(
            page_content=f"Observed result on page {i}.",
            metadata={"name": name, "page": i},
        )
        for i, name in enumerate(["A.pdf", "A.pdf", "B.pdf"], 1)
    ]
    draft = Draft(
        claims=[
            Claim(
                topic="Results",
                statement="Observed results.",
                evidence=[
                    {"source": i, "quote": docs[i - 1].page_content} for i in sources
                ],
            )
        ]
    )

    class Reviewer:
        def invoke(self, request):
            assert accepted
            assert '"topic": "Results"' in request["payload"]
            return Review(supported_indices=[1])

    monkeypatch.setattr("researchx.verification.structured", lambda *_: Reviewer())
    result = verify(None, docs, draft, ["A.pdf", "B.pdf"], None, mode=mode)
    assert bool(result.findings) is accepted
    assert result.rejected == int(not accepted)
    if accepted and mode == "Summarize":
        summary = result.findings[0]
        assert summary.topic == "A.pdf"
        assert (
            summary.statement == "Observed result on page 1. Observed result on page 2."
        )


def test_focused_gaps_search_targets_each_part(monkeypatch):
    class Planner:
        def invoke(self, request):
            return Plan(standalone="Limitations?", searches=["modality", "mismatch"])

    monkeypatch.setattr("researchx.planning.structured", lambda *_: Planner())
    _, focused = plan_search(None, "Research gaps", "Limitations?", ["A.pdf"], [], None)
    assert focused == ["Limitations?", "modality", "mismatch"]
    _, broad = plan_search(None, "Research gaps", "", ["A.pdf"], [], None)
    assert broad == FACETS
