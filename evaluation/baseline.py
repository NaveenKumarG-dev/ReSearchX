"""Capture default rankings. For pre-refactor behavior run from 4fc90f6."""

import json
from time import perf_counter

from researchx.library import Library, encoder

from .qasper import ROOT, load


def run():
    papers = load()
    model = encoder()
    with (ROOT / "reference.jsonl").open("w") as out:
        for i in range(0, len(papers), 4):
            lib = Library(model)
            batch = papers[i : i + 4]
            keys = {p.id: lib.add_pages(p.id, p.id, p.pages).id for p in batch}
            for p in batch:
                for case in p.cases:
                    for task, scope in [
                        ("single", [keys[p.id]]),
                        ("pool", list(keys.values())),
                    ]:
                        start = perf_counter()
                        docs = lib.search([case.query], scope, limit=40)
                        ms = (perf_counter() - start) * 1000
                        ranking = [
                            [d.metadata["name"], d.metadata["page"]] for d in docs
                        ]
                        print(
                            json.dumps(
                                {
                                    "qid": case.id,
                                    "paper": p.id,
                                    "task": task,
                                    "ms": ms,
                                    "ranking": ranking,
                                }
                            ),
                            file=out,
                            flush=True,
                        )
            lib.close()
            print(i + len(batch), flush=True)


if __name__ == "__main__":
    run()
