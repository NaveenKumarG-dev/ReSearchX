from math import log2

import pytest

from evaluation.metrics import metrics
from evaluation.qasper import prepare


def test_metrics():
    result = metrics([3, 1, 1], {1, 2}, 3)
    assert result == pytest.approx(
        {
            "p3": 1 / 3,
            "r3": 0.5,
            "mrr3": 0.5,
            "ndcg3": (1 / log2(3)) / (1 + 1 / log2(3)),
        }
    )
    assert metrics([], {1}, 5)["r5"] == 0


def test_alignment():
    answer = {
        "unanswerable": False,
        "yes_no": False,
        "free_form_answer": "",
        "extractive_spans": [],
        "evidence": ["long   text"],
    }
    sample = prepare(
        "id",
        {
            "full_text": [{"paragraphs": ["other", "long text"]}],
            "qas": [
                {"question_id": "q", "question": "why", "answers": [{"answer": answer}]}
            ],
        },
    )
    assert sample.cases[0].gold == {2}
    assert sample.cases[0].answers == ["no"]
