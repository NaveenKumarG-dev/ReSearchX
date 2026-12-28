"""Run predeclared paired retrieval ablations against actual Library.search."""

import json
from dataclasses import asdict
from time import perf_counter

from .frozen import original
from .metrics import metrics
from .qasper import ROOT, load


def historical_indexes():
    baseline = original()
    Chunker = baseline.chunking.Chunker
    Retrieval = baseline.retrieval.Retrieval
    Reranker = baseline.reranking.Reranker
    BGE, MINILM = baseline.embeddings.BGE, baseline.embeddings.MINILM
    strategies = {
        "baseline": Retrieval(),
        "dense": Retrieval(lexical_weight=0),
        "bm25": Retrieval(dense_weight=0),
        "dense2": Retrieval(dense_weight=2),
        "phrase": Retrieval(reranker=Reranker(phrase_weight=2)),
        "no_penalty": Retrieval(reranker=Reranker(repeat=1)),
    }
    return {
        "base": (BGE, Chunker(), strategies),
        "mini": (MINILM, Chunker(), {"mini": Retrieval()}),
        "short": (BGE, Chunker(520, 80), {"short": Retrieval()}),
        "disjoint": (BGE, Chunker(520, 0), {"disjoint": Retrieval()}),
    }


def score(row, case):
    ranking = list(dict.fromkeys(tuple(item) for item in row["ranking"]))
    gold = {(row["paper"], g) for g in case.gold}
    return {
        k: v for cutoff in [1, 5, 10] for k, v in metrics(ranking, gold, cutoff).items()
    }


def measure(lib, paper, case, scope, task, name):
    start = perf_counter()
    docs = lib.search([case.query], scope, limit=40)
    elapsed = (perf_counter() - start) * 1000
    row = {
        "qid": case.id,
        "paper": paper.id,
        "task": task,
        "method": name,
        "ms": elapsed,
        "gold": sorted(case.gold),
        "ranking": [[d.metadata["name"], d.metadata["page"]] for d in docs],
    }
    return row | score(row, case)


def run():
    papers = load()
    for index, (name, chunker, strategies) in historical_indexes().items():
        model = original().library.encoder(name)
        for i in range(0, len(papers), 4):
            path = ROOT / f"search-{index}-{i}.json"
            if path.exists():
                continue
            lib = original().library.Library(model, chunker=chunker)
            batch = papers[i : i + 4]
            start = perf_counter()
            for paper in batch:
                lib.add_pages(paper.id, paper.id, paper.pages)
            elapsed = perf_counter() - start
            rows = []
            for paper in batch:
                for case in paper.cases:
                    for task, scope in [
                        ("single", [paper.id]),
                        ("pool", list(lib.papers)),
                    ]:
                        for method, retriever in strategies.items():
                            lib.retriever = retriever
                            rows.append(measure(lib, paper, case, scope, task, method))
            record = {
                "embedding": name,
                "chunks": asdict(chunker),
                "strategies": {key: asdict(value) for key, value in strategies.items()},
                "index_seconds": elapsed,
                "passages": sum(p.passages for p in lib.papers.values()),
                "rows": rows,
            }
            lib.close()
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record))
            tmp.replace(path)
            print(index, i, round(elapsed, 2), flush=True)


if __name__ == "__main__":
    run()
