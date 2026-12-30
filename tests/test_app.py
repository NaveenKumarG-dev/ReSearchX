import json
import os

import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest
from test_assistant import Stub
from test_library import pdf

from researchx.api import Settings, create_app
from researchx.api.models import ModelRegistry
from researchx.embeddings import encoder
from researchx.neural import cross_model
from researchx.schemas import Claim, Draft
from researchx.ui.client import ResearchXClient


def press(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception
    assert not at.error


def make_api_client(*, rank_factory=cross_model, llm_factory=Stub):
    app = create_app(
        settings=Settings(load_dotenv_on_start=False),
        models=ModelRegistry(embed_factory=encoder, rank_factory=rank_factory),
        llm_factory=llm_factory,
    )
    return TestClient(app)


class ComparisonStub(Stub):
    def with_structured_output(self, schema, **kw):
        if schema != Draft:
            return super().with_structured_output(schema, **kw)

        def answer(prompt):
            passages = json.loads(prompt.messages[-1].content)["passages"]
            ids = {p["paper"]: p["source"] for p in passages}
            return Draft(
                claims=[
                    Claim(
                        topic="Study focus",
                        statement="Atlas reports 83% accuracy while Beacon discusses galaxy rotation.",
                        evidence=[
                            {
                                "source": ids["Atlas.pdf"],
                                "quote": "Atlas achieved 83% accuracy.",
                            },
                            {
                                "source": ids["Beacon.pdf"],
                                "quote": "Galaxies are rotating.",
                            },
                        ],
                    )
                ]
            )

        return RunnableLambda(answer)


@pytest.mark.integration
def test_workspace():
    with make_api_client(llm_factory=ComparisonStub) as tc:
        at = AppTest.from_file("../app.py", default_timeout=45)
        at.session_state["api_client"] = ResearchXClient(client=tc)
        at.run()
        assert not at.exception
        at.file_uploader[0].set_value(
            [
                (
                    "Atlas.pdf",
                    pdf("Atlas achieved 83% accuracy. Only one city was studied."),
                    "application/pdf",
                ),
                ("Beacon.pdf", pdf("Galaxies are rotating."), "application/pdf"),
            ]
        ).run()
        press(at, "Index papers")
        assert len(at.multiselect[0].value) == 2
        at.segmented_control[0].set_value("Search").run()
        assert at.radio[0].value == "MiniLM-L6"
        assert "MiniLM-L12" not in at.radio[0].options
        at.text_input[0].set_value("accuracy")
        press(at, "Search passages")
        assert not at.warning
        assert at.session_state.turns[-1]["results"][0]["name"] == "Atlas.pdf"
        at.radio[0].set_value("Hybrid only")
        press(at, "Search passages")
        assert at.session_state.turns[-1]["results"][0]["name"] == "Atlas.pdf"
        at.segmented_control[0].set_value("Compare").run()
        press(at, "Compare papers")
        assert at.expander[0].label == "Atlas.pdf · PDF p. 1"
        assert at.expander[1].label == "Beacon.pdf · PDF p. 1"
        assert len(at.get("download_button")) == 1
        press(at, "Clear conversation")
        assert not at.session_state.turns
        press(at, "Clear library and history")
        assert not at.multiselect


@pytest.mark.integration
def test_single_paper_ranking_and_fallback():
    with make_api_client() as tc:
        at = AppTest.from_file("../app.py", default_timeout=90)
        at.session_state["api_client"] = ResearchXClient(client=tc)
        at.run()
        at.file_uploader[0].set_value(
            [
                (
                    "Atlas.pdf",
                    pdf("Solar wind flows.", "The graph has two edges."),
                    "application/pdf",
                )
            ]
        ).run()
        press(at, "Index papers")
        at.segmented_control[0].set_value("Search").run()
        at.radio[0].set_value("MiniLM-L12")
        at.text_input[0].set_value("solar wind")
        press(at, "Search passages")
        assert not at.warning
        assert at.session_state.turns[-1]["results"][0]["page"] == 1

    class FailingRanker:
        def rerank(self, *_args, **_kwargs):
            raise RuntimeError("unavailable")

    with make_api_client(rank_factory=lambda _name: FailingRanker()) as tc:
        at = AppTest.from_file("../app.py", default_timeout=90)
        at.session_state["api_client"] = ResearchXClient(client=tc)
        at.run()
        at.file_uploader[0].set_value(
            [
                (
                    "Atlas.pdf",
                    pdf("Solar wind flows.", "The graph has two edges."),
                    "application/pdf",
                )
            ]
        ).run()
        press(at, "Index papers")
        at.segmented_control[0].set_value("Search").run()
        at.text_input[0].set_value("solar wind")
        press(at, "Search passages")
        assert "Showing hybrid results" in at.warning[0].value
        assert at.session_state.turns[-1]["results"][0]["page"] == 1


@pytest.mark.live
@pytest.mark.skipif(os.getenv("RUN_LIVE") != "1", reason="Opt-in Gemini UI test")
def test_live_conversation():
    with make_api_client(llm_factory=lambda: None) as tc:
        at = AppTest.from_file("../app.py", default_timeout=480)
        at.session_state["api_client"] = ResearchXClient(client=tc)
        at.run()
        at.file_uploader[0].set_value(
            [
                (
                    "Atlas.pdf",
                    pdf(
                        "Atlas used an optical scanner.", "Atlas achieved 83% accuracy."
                    ),
                    "application/pdf",
                ),
                (
                    "Beacon.pdf",
                    pdf(
                        "Beacon used a thermal scanner.",
                        "Beacon achieved 89% accuracy.",
                    ),
                    "application/pdf",
                ),
            ]
        ).run()
        press(at, "Index papers")
        at.text_input[0].set_value("Which paper used an optical scanner?")
        press(at, "Ask Gemini")
        assert any(
            s["name"] == "Atlas.pdf" and s["page"] == 1
            for f in at.session_state.turns[-1]["answer"]["findings"]
            for s in f["sources"]
        )
        at.text_input[0].set_value("What accuracy did that study achieve?")
        press(at, "Ask Gemini")
        assert any(
            "83" in f["statement"]
            and any(s["name"] == "Atlas.pdf" and s["page"] == 2 for s in f["sources"])
            for f in at.session_state.turns[-1]["answer"]["findings"]
        )
