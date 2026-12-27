"""Run against original checkout cef54a9 with only the PDF reader substituted."""

import json
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from researchx.library import Library, encoder

from .qasper import ROOT, load


def add(lib, p):
    pages = [SimpleNamespace(extract_text=lambda text=t: text) for t in p.pages]
    with patch(
        "researchx.library.PdfReader",
        return_value=SimpleNamespace(is_encrypted=False, pages=pages),
    ):
        return lib.add(p.id, b"%PDF-" + p.id.encode()).id


def run():
    papers = load()
    model = encoder()
    with (ROOT / "original.jsonl").open("w") as out:
        for i in range(0, len(papers), 4):
            lib = Library(model)
            batch = papers[i : i + 4]
            keys = {p.id: add(lib, p) for p in batch}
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
            lib.db.close()
            print(i + len(batch), flush=True)


if __name__ == "__main__":
    run()
