"""Recompute ranking metrics and paired intervals from complete saved cohorts."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from .metrics import metrics
from .qasper import ROOT, load
from .summary import interval

METHODS = ("old_hybrid", "hybrid", "old_l6", "l6", "l12")
TASKS = ("single", "pool")


def validate(rows, papers, group):
    cases = {case.id: (p, case) for p in papers for case in p.cases}
    expected = {
        (qid, task, name) for qid in cases for task in TASKS for name in METHODS
    }
    pages = {(p.id, i) for p in papers for i in range(1, len(p.pages) + 1)}
    for row in rows:
        key = row["qid"], row["task"], row["method"]
        if key not in expected or row["group"] != group:
            raise ValueError("Unexpected or duplicate observation")
        expected.remove(key)
        paper, case = cases[row["qid"]]
        ranking = [tuple(pair) for pair in row["ranking"]]
        if not set(ranking) <= pages or (
            row["task"] == "single" and any(pid != paper.id for pid, _ in ranking)
        ):
            raise ValueError("Passage outside selected scope")
        unique = list(dict.fromkeys(ranking))
        gold = {(paper.id, i) for i in case.gold}
        scores = metrics(unique, gold, 5) | metrics(unique, gold, 10)
        scores["p1"] = int(bool(ranking) and ranking[0] in gold)
        scores["slot_ndcg10"] = metrics(ranking, gold, 10)["ndcg10"]
        if any(
            not math.isclose(row[k], v, rel_tol=0.0, abs_tol=1e-12)
            for k, v in scores.items()
        ):
            raise ValueError("Inconsistent ranking metrics")
    if expected:
        raise ValueError("Missing paired observations")


def summarize(start, stop, output):
    papers = load(stop)
    if not 0 <= start < stop <= len(papers) or start % 4 or stop % 4:
        raise ValueError("Choose complete groups of four")
    rows = []
    for g in range(start, stop, 4):
        batch = json.loads((output / f"group-{g}.json").read_text())
        validate(batch, papers[g : g + 4], g)
        rows.extend(batch)
    for task in TASKS:
        arms = {
            method: [r for r in rows if r["task"] == task and r["method"] == method]
            for method in METHODS
        }
        for method, arm in arms.items():
            stats = {
                k: round(mean(r[k] for r in arm), 4)
                for k in ("p1", "p5", "r5", "r10", "mrr10", "ndcg10", "slot_ndcg10")
            }
            print(
                task,
                method,
                len(arm),
                stats,
                "median ms",
                round(median(r["ms"] for r in arm), 1),
            )
            refs = ["old_hybrid"] if method == "hybrid" else ["old_l6", "hybrid"]
            if method == "l12":
                refs.append("l6")
            for ref in refs:
                if ref != method and not method.startswith("old"):
                    print(
                        "  vs",
                        ref,
                        {
                            k: [round(v, 4) for v in interval(arm, arms[ref], k)]
                            for k in ("ndcg10", "r5", "r10")
                        },
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=224)
    parser.add_argument("--stop", type=int, default=280)
    parser.add_argument("--output", type=Path, default=ROOT / "comparison")
    summarize(**vars(parser.parse_args()))
