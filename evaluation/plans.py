"""Isolate rewriting effects on single-paper Ask using saved Gemini plans."""

import json
from statistics import mean

from .challenge import OUT
from .cross import order
from .frozen import original
from .metrics import metrics
from .qasper import load


def measure(docs, case):
    ids = list(dict.fromkeys(d.metadata["page"] for d in docs[:14]))
    return (
        metrics(ids, case.gold, 10)
        | metrics(ids, case.gold, 5)
        | metrics(ids, case.gold, 14)
    )


def run():
    model = original().library.encoder()
    ranker = original().neural.cross_model()
    records = []
    for n, paper in enumerate(load()[::3]):
        trace = OUT / f"answers-{n}.json"
        if not trace.exists():
            continue
        path = OUT / f"plans-{n}.json"
        row = json.loads(trace.read_text())
        case = paper.cases[0]
        if not path.exists():
            lib = original().library.Library(model)
            try:
                lib.add_pages(paper.id, paper.id, paper.pages)
                plan = row["queries"]
                scores = {}
                for name, queries in [
                    ("raw", [case.query]),
                    ("standalone", plan[:1]),
                    ("combined", list(dict.fromkeys([case.query, *plan]))),
                    ("planned", plan),
                ]:
                    docs = lib.search(queries, [paper.id], limit=16, balanced=True)
                    scores[name] = measure(docs, case)
                if row["pages"] != [d.metadata["page"] for d in docs[:14]]:
                    raise ValueError("Replayed plan differs from live context")
                logits = list(
                    ranker.rerank(
                        case.query, [d.page_content for d in docs], batch_size=8
                    )
                )
                scores["fusion"] = measure([docs[i] for i in order(logits, True)], case)
            finally:
                lib.close()
            path.write_text(
                json.dumps({"qid": case.id, "queries": plan, "scores": scores})
            )
        record = json.loads(path.read_text())
        if record["qid"] != case.id or record["queries"] != row["queries"]:
            raise ValueError("Stale plan")
        records.append(record["scores"])
    if len(records) != 16:
        print("Incomplete sample", len(records))
        return
    for key in records[0]:
        print(
            key,
            {
                m: round(mean(row[key][m] for row in records), 4)
                for m in ["r5", "ndcg10", "r14"]
            },
        )


if __name__ == "__main__":
    run()
