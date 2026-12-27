"""Test whether narrowing verified statements improves attribution without losing coverage."""

import json
from time import perf_counter

from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback
from pydantic import BaseModel

from researchx.generation import gemini, payload, structured
from researchx.verification import percentages_supported

from .challenge import OUT
from .qasper import load


class Edit(BaseModel):
    index: int
    statement: str


class Changes(BaseModel):
    edits: list[Edit]


INSTRUCTION = """Act as a scientific copy editor. For each finding, check every factual assertion against only its cited quotes, including the scope, causality, comparisons and certainty. Return one edit per input index. Retain the exact statement if it is directly useful and fully entailed. Otherwise narrow it to the strongest directly relevant fact that its quotes entail, preserving all necessary qualifiers. Never add a result, infer absence, or generalize beyond the evidence. Avoid interpreting markup as values. Use empty text for tangential or wholly unsupported findings. No markdown."""


def revise(model, question, findings):
    if not findings:
        return {}
    result = structured(model, Changes, INSTRUCTION).invoke(
        payload(
            question=question,
            findings=[
                {
                    "index": i,
                    "statement": f["statement"],
                    "quotes": [
                        {"paper": s["name"], "quote": s["quote"]} for s in f["sources"]
                    ],
                }
                for i, f in enumerate(findings)
            ],
        )
    )
    if sorted(e.index for e in result.edits) != list(range(len(findings))):
        raise ValueError("Missing edits")
    return {
        e.index: e.statement.strip()
        for e in result.edits
        if e.statement.strip()
        and percentages_supported(
            e.statement, [s["quote"] for s in findings[e.index]["sources"]]
        )
    }


def run():
    load_dotenv()
    model = gemini()
    for n, p in enumerate(load()[::3]):
        path = OUT / f"edited-{n}.json"
        source = OUT / f"answers-{n}.json"
        if path.exists() or not source.exists():
            continue
        row = json.loads(source.read_text())
        baseline = row["arms"]["baseline"]
        findings = baseline["answer"]["findings"]
        start = perf_counter()
        try:
            with get_usage_metadata_callback() as usage:
                edits = revise(model, row["queries"][0], findings)
            revised = [
                f | {"statement": edits[i]}
                for i, f in enumerate(findings)
                if i in edits
            ]
            row["arms"] = {
                "baseline": baseline,
                "edited": {
                    "answer": {"findings": revised},
                    "usage": usage.usage_metadata,
                    "seconds": perf_counter() - start,
                },
            }
            path.write_text(json.dumps(row))
            print(p.id, len(revised), flush=True)
        except Exception as exc:  # noqa: BLE001 - avoid exposing provider details
            print(n, type(exc).__name__, flush=True)


if __name__ == "__main__":
    run()
