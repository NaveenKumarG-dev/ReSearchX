"""Paired Search evaluation against the actual pre-change package."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from researchx import library, neural

from .frozen import original
from .metrics import metrics
from .qasper import ROOT, load


def record(case, paper, task, group, name, docs, seconds):
    ranking = [(d.metadata["id"], d.metadata["page"]) for d in docs]
    unique = list(dict.fromkeys(ranking))
    gold = {(paper.id, pg) for pg in case.gold}
    return dict(
        qid=case.id,
        group=group,
        task=task,
        method=name,
        ranking=ranking,
        ms=1000 * seconds,
        p1=int(bool(ranking) and ranking[0] in gold),
        slot_ndcg10=metrics(ranking, gold, 10)["ndcg10"],
        **metrics(unique, gold, 5),
        **metrics(unique, gold, 10),
    )


@dataclass
class Engines:
    before: library.Library
    after: library.Library
    fast: object
    deep: object


def compare_query(engines, case, paper, task, scope, group):
    rows = []

    def save(name, docs, seconds):
        rows.append(record(case, paper, task, group, name, docs, seconds))

    t = perf_counter()
    docs = engines.before.search([case.query], scope, limit=16)
    initial = perf_counter() - t
    save("old_hybrid", docs, initial)
    t = perf_counter()
    ranked = original().neural.rerank(engines.fast, case.query, docs)
    save("old_l6", ranked, initial + perf_counter() - t)
    t = perf_counter()
    docs = engines.after.search([case.query], scope, limit=32)
    elapsed = perf_counter() - t
    save("hybrid", docs, elapsed)
    for name, model, order, depth in [
        ("l6", engines.fast, neural.search_order, 16),
        ("l12", engines.deep, neural.z_fusion_order, 32),
    ]:
        t = perf_counter()
        ranked = neural.rerank(
            model,
            case.query,
            docs[:depth],
            ordering=order,
            depth=depth,
        )
        save(name, ranked, elapsed + perf_counter() - t)
    return rows


def run(start, stop, output):
    papers = load(stop)
    if not 0 <= start < stop <= len(papers) or start % 4 or stop % 4:
        raise ValueError("Choose complete groups of four")
    output.mkdir(parents=True, exist_ok=False)
    old, rank = original().library, original().neural
    encoders = [old.encoder(), library.encoder()]
    fast, deep = rank.cross_model(), neural.cross_model(neural.L12)
    for g in range(start, stop, 4):
        group = papers[g : g + 4]
        before, after = old.Library(encoders[0]), library.Library(encoders[1])
        engines = Engines(before, after, fast, deep)
        rows = []
        try:
            for lib in (before, after):
                for paper in group:
                    lib.add_pages(paper.id, paper.id, paper.pages)
            for p in group:
                for c in p.cases:
                    for task, scope in [
                        ("single", [p.id]),
                        ("pool", list(before.papers)),
                    ]:
                        rows.extend(compare_query(engines, c, p, task, scope, g))
        finally:
            before.close()
            after.close()
        (output / f"group-{g}.json").write_text(json.dumps(rows))
        print(g, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=224)
    parser.add_argument("--stop", type=int, default=280)
    parser.add_argument("--output", type=Path, default=ROOT / "comparison")
    run(**vars(parser.parse_args()))
