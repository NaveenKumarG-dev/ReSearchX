"""Paired challengers against the original, ordered QASPER sample."""

import json
import re
from time import perf_counter

from .frozen import original
from .qasper import ROOT, load
from .search import score

OUT = ROOT / "challengers"
FILLER = frozenset(
    [
        "what",
        "which",
        "who",
        "why",
        "how",
        "when",
        "where",
        "do",
        "does",
        "were",
        "did",
        "was",
        "have",
        "has",
        "is",
        "are",
        "can",
        "could",
        "would",
        "should",
        "the",
        "their",
        "they",
        "them",
        "this",
        "that",
        "paper",
        "authors",
        "study",
        "a",
        "an",
        "in",
        "on",
        "of",
        "for",
        "to",
        "it",
        "by",
    ]
)
EXPANSIONS = {
    "dataset": "datasets corpus benchmark training data",
    "baseline": "compared baselines comparison",
    "metric": "evaluation measures scores",
    "limitation": "limitations future work",
    "model": "architecture models",
}


def rewrite(query):
    terms = [w for w in re.findall(r"[\w-]+", query) if w.lower() not in FILLER]
    keywords = " ".join(terms)
    return (
        " ".join(
            [keywords, *[v for k, v in EXPANSIONS.items() if k in keywords.lower()]]
        ).strip()
        or query
    )


def record(p, case, task, method, docs, elapsed, group):
    row = {
        "group": group,
        "method": method,
        "paper": p.id,
        "task": task,
        "qid": case.id,
        "ms": elapsed,
        "ranking": [[d.metadata["name"], d.metadata["page"]] for d in docs],
    }
    return row | score(row, case)


def capture():
    OUT.mkdir(exist_ok=True, parents=True)
    papers = load(96)
    model = original().library.encoder()
    for group in range(0, len(papers), 4):
        path = OUT / f"batch-{group}.json"
        if path.exists():
            continue
        batch = papers[group : group + 4]
        lib = original().library.Library(model)
        for paper in batch:
            lib.add_pages(paper.id, paper.id, paper.pages)
        expected = (
            {
                (r["qid"], r["task"]): r["ranking"]
                for r in json.loads((ROOT / f"search-base-{group}.json").read_text())[
                    "rows"
                ]
                if r["method"] == "baseline"
            }
            if group < 48
            else {}
        )
        rows = []
        for p in batch:
            for case in p.cases:
                query = case.query
                expanded = rewrite(query)
                for task, scope in [("single", [p.id]), ("pool", list(lib.papers))]:
                    for method, queries in [
                        ("baseline", [query]),
                        ("rewrite", [expanded]),
                        ("dual", list(dict.fromkeys([query, expanded]))),
                    ]:
                        start = perf_counter()
                        docs = lib.search(queries, scope, limit=40)
                        row = record(
                            p,
                            case,
                            task,
                            method,
                            docs,
                            (perf_counter() - start) * 1000,
                            group,
                        )
                        if (
                            method == "baseline"
                            and expected
                            and row["ranking"] != expected[case.id, task]
                        ):
                            raise ValueError("Baseline rankings changed")
                        if method == "baseline":
                            row["texts"] = [d.page_content for d in docs[:16]]
                        rows.append(row)
        lib.close()
        path.write_text(json.dumps(rows))
        print(group, len(rows), flush=True)


if __name__ == "__main__":
    capture()
