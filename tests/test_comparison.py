"""Checks for the paired benchmark, including malformed result files."""

import json
from types import SimpleNamespace

import pytest

from evaluation.compare_scores import METHODS, TASKS, validate
from evaluation.comparison import record
from evaluation.faithfulness import summarize
from evaluation.judge import digest, items
from evaluation.qasper import Case, Paper

CASE = Case("q", "What is the result?", {1}, ["It was successful."])
PAPER = Paper("a", ["It was successful.", "Background."], [CASE], 1)


def test_comparison_checks_every_arm_and_displayed_duplicates():
    docs = [SimpleNamespace(metadata={"id": "a", "page": i}) for i in [2, 2, 1]]
    rows = [record(CASE, PAPER, t, 0, m, docs, 0) for t in TASKS for m in METHODS]
    assert rows[0]["ndcg10"] > rows[0]["slot_ndcg10"]
    validate(rows, [PAPER], 0)
    with pytest.raises(ValueError, match="Missing"):
        validate(rows[:-1], [PAPER], 0)
    with pytest.raises(ValueError, match="duplicate"):
        validate(rows + rows[:1], [PAPER], 0)
    rows[0]["ranking"] = [("b", 1)]
    with pytest.raises(ValueError, match="scope"):
        validate(rows, [PAPER], 0)


def test_live_summary_counts_abstention_and_checks_source(tmp_path, monkeypatch):
    from evaluation import faithfulness
    from researchx import library

    monkeypatch.setattr(faithfulness, "sample", lambda: [PAPER])
    monkeypatch.setattr(
        faithfulness, "original", lambda: SimpleNamespace(library=library)
    )
    source = {
        "name": "a",
        "page": 1,
        "quote": PAPER.pages[0],
        "passage": PAPER.pages[0],
    }
    claim = {"statement": "Successful.", "sources": [source]}
    rows = {}
    for arm in ["before", "after"]:
        rows[arm] = {
            "qid": "q",
            "model": "stub",
            "pages": [1, 2],
            "seconds": 1,
            "usage": {},
            "answer": {"findings": [claim] if arm == "after" else [], "rejected": 0},
        }
        (tmp_path / f"0-{arm}.json").write_text(json.dumps(rows[arm]))
    audit = {
        "model": "judge",
        "digest": digest(items(CASE, rows), "judge"),
        "grades": [
            {"profile": "after", "index": 0, "supported": True, "relevant": True}
        ],
    }
    (tmp_path / "0-audit.json").write_text(json.dumps(audit))
    totals = summarize(tmp_path)
    assert totals["before"]["full"] == 0
    assert totals["after"]["full"] == totals["after"]["citations"] == 1
    source["page"] = 2
    (tmp_path / "0-after.json").write_text(json.dumps(rows["after"]))
    with pytest.raises(ValueError, match="Invalid citation"):
        summarize(tmp_path)
