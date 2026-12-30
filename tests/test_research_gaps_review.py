import json

from langchain_core.documents import Document

from researchx.schemas import Answer, Citation, Finding, GapDecision, GapReview
from researchx.verification import review_research_gaps


def test_gap_review_can_withhold_proposal_reported_in_another_paper(monkeypatch):
    source = Citation(
        "A.pdf", 2, "Bidirectional context matters.", "Bidirectional context matters."
    )
    new_source = Citation(
        "B.pdf",
        8,
        "Evaluation was limited to English.",
        "Evaluation was limited to English.",
    )
    repeated = Finding(
        "Proposed ablation",
        "Compare left-context-only and bidirectional encoders.",
        (source,),
    )
    retained = Finding(
        "Reported limitation", "Evaluation was limited to English.", (new_source,)
    )
    answer = Answer([repeated, retained], [], 2)
    prior_result = "We ablated left-context-only versus bidirectional pretraining."

    class Library:
        def search(self, queries, scope, *, limit, balanced):
            assert scope == ["paper-a", "paper-b"]
            assert balanced and limit >= len(scope)
            assert queries in ([repeated.statement], [retained.statement])
            return [Document(page_content=prior_result, metadata={"name": "B.pdf"})]

    class Reviewer:
        def invoke(self, request):
            checks = json.loads(request["payload"])["findings"]
            duplicate, limitation = checks
            assert duplicate["cited_passages"][0]["paper"] == "A.pdf"
            assert duplicate["experiment_search"] == [
                {"paper": "B.pdf", "text": prior_result}
            ]
            assert limitation["statement"] == retained.statement
            return GapReview(
                decisions=[
                    GapDecision(index=1, classification="already_reported"),
                    GapDecision(index=2, classification="reported_limitation"),
                ]
            )

    monkeypatch.setattr("researchx.verification.structured", lambda *_: Reviewer())
    result = review_research_gaps(
        None, Library(), ["paper-a", "paper-b"], answer, ["A.pdf", "B.pdf"], ""
    )
    assert result == Answer([retained], ["A.pdf"], 3)
