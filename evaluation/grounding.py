"""Controlled writer ablation. Reuse plans, documents, review and grading rubric."""

import json
import os
from dataclasses import asdict
from time import perf_counter

from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback

from researchx.generation import gemini, payload, writer_chain
from researchx.planning import TASKS, plan_search

from .challenge import OUT
from .frozen import original
from .judge import read
from .qasper import load

GUIDANCE = """Select direct evidence before drafting. Give the minimum set of atomic findings that answers the question. Keep the conditions, scope and uncertainty of each source. A list of examples is not an exhaustive list. Do not infer that something is absent from a study just because it is absent from the excerpts. Never read a formula placeholder, citation marker or identifier as a measured value. Use only numbers and comparisons explicitly stated in the quotes. If quantitative evidence is missing, give the reported direction when supported and avoid inventing the size. Skip related background that does not answer the question."""


def trial(model, names, query, docs, variant):
    start = perf_counter()
    instruction = TASKS["Ask"]
    if variant == "focused":
        instruction += " " + GUIDANCE
    with get_usage_metadata_callback() as usage:
        draft = writer_chain(model, instruction).invoke(
            payload(
                question=query,
                papers=names,
                passages=[
                    {"source": i, "paper": d.metadata["name"], "text": d.page_content}
                    for i, d in enumerate(docs, 1)
                ],
            )
        )
        checks = original().verification
        result = checks.guard_percentages(
            checks.verify(model, docs, draft, names, None), names
        )
    return {
        "answer": asdict(result),
        "usage": usage.usage_metadata,
        "seconds": perf_counter() - start,
    }


def run():
    load_dotenv()
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = read("baseline")
    model = gemini()
    embedding = original().library.encoder()
    for n, paper in enumerate(load()[::3]):
        case = paper.cases[0]
        path = OUT / f"answers-{n}.json"
        if path.exists():
            continue
        lib = original().library.Library(embedding)
        try:
            key = lib.add_pages(paper.id, paper.id, paper.pages).id
            if n % 2 == 0:
                queries = baseline[case.id]["queries"]
                query = queries[0]
            else:
                query, queries = plan_search(model, "Ask", case.query, [key], [], None)
            docs = lib.search(queries, [key], limit=14, balanced=True)
            pages = [d.metadata["page"] for d in docs]
            if n % 2 == 0 and pages != baseline[case.id]["pages"]:
                raise ValueError("Changed evidence")
            arms = {}
            if n % 2 == 0:
                arms["baseline"] = baseline[case.id]
            else:
                arms["baseline"] = trial(model, [key], query, docs, "baseline")
            arms["focused"] = trial(model, [key], query, docs, "focused")
            row = {
                "qid": case.id,
                "name": key,
                "model": os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
                "queries": queries,
                "pages": pages,
                "arms": arms,
            }
            path.write_text(json.dumps(row))
            print(n, [len(r["answer"]["findings"]) for r in arms.values()], flush=True)
        except Exception as exc:  # noqa: BLE001 - no raw provider diagnostics
            print(n, type(exc).__name__, flush=True)
        finally:
            lib.close()


if __name__ == "__main__":
    run()
