"""Check real UI-sized inference against the traces, including actual timing."""

import json
from statistics import median
from time import perf_counter

from .frozen import original
from .qasper import load
from .trace_search import COUNT, RUN, save


def run():
    neural = original().neural
    papers = load(COUNT)
    embedding = original().library.encoder()
    ranker = neural.cross_model()
    rows = []
    for group in (0, 48, 96):
        batch = papers[group : group + 4]
        trace = json.loads((RUN / f"trace-{group}.json").read_text())
        scores = json.loads((RUN / f"logits-{group}.json").read_text())
        lib = original().library.Library(embedding)
        try:
            for p in batch:
                lib.add_pages(p.id, p.id, p.pages)
            for p in batch:
                if not p.cases:
                    continue
                case = p.cases[0]
                for task, scope in [("single", [p.id]), ("pool", list(lib.papers))]:
                    row = next(
                        r
                        for r in trace["rows"]
                        if r["qid"] == case.id and r["task"] == task
                    )
                    ids = row["ranking"][: neural.DEPTH]
                    logits = [scores[case.id][str(i)] for i in ids]
                    order = (
                        ("base", "current")
                        if len(rows) % 4 < 2
                        else ("current", "base")
                    )
                    result = {"task": task, "qid": case.id}
                    for label in order:
                        started = perf_counter()
                        docs = lib.search([case.query], scope, limit=neural.DEPTH)
                        actual = neural.rerank(
                            ranker,
                            case.query,
                            docs,
                            **(
                                {"ordering": neural.fused_order}
                                if label == "base"
                                else {}
                            ),
                        )
                        result[label] = 1000 * (perf_counter() - started)
                        expected = (
                            neural.fused_order
                            if label == "base"
                            else neural.search_order
                        )(logits)
                        if [
                            [d.metadata["id"], d.metadata["page"], d.page_content]
                            for d in actual
                        ] != [trace["corpus"][str(ids[i])] for i in expected]:
                            raise ValueError(
                                "Live ordering or provenance differs from replay"
                            )
                    rows.append(result)
        finally:
            lib.close()
    save(RUN / "timings.json", rows)
    print(len(rows), {key: median(r[key] for r in rows) for key in ["base", "current"]})


if __name__ == "__main__":
    run()
