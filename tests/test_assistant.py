import os

import pytest
from dotenv import load_dotenv
from langchain_core.runnables import RunnableLambda
from test_library import Model, pdf

from researchx.assistant import Claim, Draft, Plan, Review, analyze
from researchx.library import Library, encoder


def sample(model):
    lib = Library(model)
    lib.add(
        "Atlas.pdf",
        pdf(
            "Atlas uses a convolutional network on Orion17.",
            "Atlas achieved 83% accuracy. Only one city was studied.",
        ),
    )
    lib.add(
        "Beacon.pdf",
        pdf(
            "Beacon uses a transformer on Orion17.",
            "Beacon achieved 89% accuracy. Rural testing remains future work.",
        ),
    )
    return lib


class Stub:
    def with_structured_output(self, schema, **kw):
        def answer(prompt):
            if schema == Plan:
                assert "previous turn" in str(prompt)
                return Plan(standalone="accuracy", searches=[])
            if schema == Review:
                return Review(supported_indices=[1])

            def claim(n, q):
                return Claim(
                    topic="Metric",
                    statement="Atlas achieved 83% accuracy.",
                    evidence=[{"source": n, "quote": q}],
                )

            return Draft(
                claims=[
                    claim(1, "Atlas achieved 83% accuracy."),
                    claim(0, "Atlas achieved 83% accuracy."),
                    claim(1, "Invented quotation."),
                    claim(1, "Only one city was studied."),
                ]
            )

        return RunnableLambda(answer)


def test_filters():
    lib = sample(Model())
    out = analyze(lib, list(lib.papers), "Ask", "How well?", ["previous turn"], Stub())
    assert out.rejected == 3
    assert out.missing == ["Beacon.pdf"]
    assert out.findings[0].sources[0].page == 2


@pytest.mark.live
@pytest.mark.skipif(os.getenv("RUN_LIVE") != "1", reason="Opt-in Gemini test")
@pytest.mark.parametrize("mode", ["Compare", "Summarize", "Research gaps", "Ask"])
def test_live(mode):
    load_dotenv()
    lib = sample(encoder())
    question = "What accuracy did they achieve?" if mode == "Ask" else ""
    history = ["Discuss Atlas and Beacon."] if mode == "Ask" else []
    answer = analyze(lib, list(lib.papers), mode, question, history)
    assert answer.findings
    if mode != "Research gaps":
        assert not answer.missing
    if mode == "Ask":
        text = " ".join(f.statement for f in answer.findings)
        assert "83" in text and "89" in text
        assert all(s.page == 2 for f in answer.findings for s in f.sources)
