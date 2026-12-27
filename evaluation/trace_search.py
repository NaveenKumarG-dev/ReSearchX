"""Capture query-independent corpus and paired retrieval stages without modifying prior runs."""

import json
from time import perf_counter

from researchx.embeddings import encoder
from researchx.library import Library
from researchx.neural import cross_model

from .qasper import ROOT, load

RUN = ROOT / "diagnosis-v1"
WIDTH = 32
COUNT = 144


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def capture(papers, start, model):
    lib = Library(model)
    group = papers[start : start + 4]
    for paper in group:
        lib.add_pages(paper.id, paper.id, paper.pages)
    rows = []
    corpus = {
        i: [d.metadata["id"], d.metadata["page"], d.page_content]
        for i, d in lib.store.fetch(
            [r[0] for r in lib.store.db.execute("SELECT rowid FROM passages")]
        ).items()
    }
    by_key = {tuple(v): i for i, v in corpus.items()}
    for p in group:
        for case in p.cases:
            query = case.query
            qv = next(iter(model.query_embed([query])))
            for task, scope in [("single", [p.id]), ("pool", list(lib.papers))]:
                start_time = perf_counter()
                docs = lib.search([query], scope, limit=80)
                ms = 1000 * (perf_counter() - start_time)
                ranking = [
                    by_key[d.metadata["id"], d.metadata["page"], d.page_content]
                    for d in docs
                ]
                rows.append(
                    {
                        "qid": case.id,
                        "task": task,
                        "paper": p.id,
                        "ms": ms,
                        "dense": lib.store.dense(scope, qv, 40),
                        "lexical": lib.store.lexical(scope, query, 40),
                        "ranking": ranking,
                    }
                )
    lib.close()
    return {"corpus": corpus, "rows": rows}


def run():
    RUN.mkdir(parents=True, exist_ok=True)
    papers = load(COUNT)
    queries = {c.id: c.query for p in papers for c in p.cases}
    model = encoder()
    ranker = cross_model()
    for start in range(0, COUNT, 4):
        path = RUN / f"trace-{start}.json"
        if not path.exists():
            save(path, capture(papers, start, model))
        trace = json.loads(path.read_text())
        scores = RUN / f"logits-{start}.json"
        if scores.exists():
            continue
        texts = trace["corpus"]
        jobs = {}
        for r in trace["rows"]:
            jobs.setdefault(r["qid"], set()).update(r["ranking"][:WIDTH])
        result = {}
        then = perf_counter()
        for qid, indices in jobs.items():
            # Sort by length to limit padding. A passage shared by scopes is scored once.
            ids = sorted(indices, key=lambda i: (len(texts[str(i)][2]), i))
            logits = ranker.rerank(
                queries[qid], [texts[str(i)][2] for i in ids], batch_size=8
            )
            result[qid] = dict(zip(ids, logits, strict=True))
        save(scores, result)
        print(start, len(jobs), round(perf_counter() - then, 2), flush=True)


if __name__ == "__main__":
    run()
