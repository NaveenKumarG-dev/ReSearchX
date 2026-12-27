import pytest
from streamlit.testing.v1 import AppTest
from test_assistant import Stub
from test_library import pdf

from researchx import assistant


def press(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception
    assert not at.error


@pytest.mark.integration
def test_workspace(monkeypatch):
    monkeypatch.setattr(assistant, "gemini", lambda: Stub())
    at = AppTest.from_file("../app.py", default_timeout=45).run()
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
    at.text_input[0].set_value("accuracy")
    press(at, "Search passages")
    assert at.session_state.turns[-1]["results"][0].metadata["name"] == "Atlas.pdf"
    at.segmented_control[0].set_value("Compare").run()
    press(at, "Compare papers")
    assert at.expander[0].label == "Atlas.pdf · PDF p. 1"
    assert len(at.get("download_button")) == 1
    press(at, "Clear conversation")
    assert not at.session_state.turns
    press(at, "Clear library and history")
    assert not at.multiselect
