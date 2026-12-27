"""Grade each question in isolation with hidden arm names."""

import json

from .challenge import OUT
from .judge import grade, grader
from .qasper import load

TRIALS = {
    "focused": ("answers", "grade"),
    "edited": ("edited", "audit"),
    "ranked": ("ranked", "rankgrade"),
}


def run(variant):
    prefix, label = TRIALS[variant]
    model, judge = grader()
    for n, paper in enumerate(load()[::3]):
        path = OUT / f"{prefix}-{n}.json"
        if not path.exists():
            continue
        row = json.loads(path.read_text())
        case = paper.cases[0]
        if row["qid"] != case.id:
            raise ValueError("Case mismatch")
        try:
            grade(case, row["arms"], OUT / f"{label}-{n}.json", model, judge)
        except Exception as exc:  # noqa: BLE001 - avoid logging secrets
            print(n, type(exc).__name__, flush=True)


if __name__ == "__main__":
    for variant in TRIALS:
        run(variant)
