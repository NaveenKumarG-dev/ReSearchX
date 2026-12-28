"""Rerank the same top sixteen text chunks, preserving the tail."""

import json
from time import perf_counter

from researchx.neural import fused_order

from .challenge import OUT
from .frozen import original
from .qasper import load
from .search import score


def order(logits, fuse=False):
    return (
        fused_order(logits)
        if fuse
        else sorted(range(len(logits)), key=logits.__getitem__, reverse=True)
    )


def run():
    papers = load(96)
    cases = {case.id: case for paper in papers for case in paper.cases}
    model = original().neural.cross_model()
    for i in range(0, len(papers), 4):
        path = OUT / f"rerank-{i}.json"
        if path.exists():
            continue
        rows = []
        for row in json.loads((OUT / f"batch-{i}.json").read_text()):
            if row["method"] != "baseline":
                continue
            case = cases[row["qid"]]
            texts = row.pop("texts")
            start = perf_counter()
            logits = list(model.rerank(case.query, texts, batch_size=8))
            ms = row["ms"] + (perf_counter() - start) * 1000
            if len(logits) != len(texts):
                raise ValueError("Incomplete scores")
            for method in ["cross", "fusion"]:
                indices = order(logits, method == "fusion")
                ranking = [row["ranking"][j] for j in indices] + row["ranking"][
                    len(indices) :
                ]
                new = row | {"ranking": ranking, "method": method, "ms": ms}
                rows.append(new | score(new, case))
        path.write_text(json.dumps(rows))
        print(i, flush=True)


if __name__ == "__main__":
    run()
