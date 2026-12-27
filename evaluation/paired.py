"""Score only complete paired cohorts. Resample the original four-paper groups."""

import json
from statistics import mean, median

from .assess import TRIALS
from .challenge import OUT
from .judge import digest, items
from .qasper import load
from .summary import interval


def retrieval(papers, start, size=48):
    methods = ["baseline", "rewrite", "dual", "cross", "fusion"]
    results = {}
    rows = []
    for i in range(start, start + size, 4):
        for label in ["batch", "rerank"]:
            rows.extend(json.loads((OUT / f"{label}-{i}.json").read_text()))
    for scope in ["single", "pool"]:
        ref = [r for r in rows if r["task"] == scope and r["method"] == "baseline"]
        expected = {c.id for p in papers[start : start + size] for c in p.cases}
        results[scope] = {}
        for method in methods:
            current = [r for r in rows if r["task"] == scope and r["method"] == method]
            if len(current) != len(expected) or {r["qid"] for r in current} != expected:
                raise ValueError("Question set mismatch")
            stats = {
                key: mean(r[key] for r in current)
                for key in ["p1", "p5", "r5", "r10", "mrr10", "ndcg10"]
            }
            stats.update(
                n=len(current),
                median_ms=median(r["ms"] for r in current),
                ci=interval(current, ref),
                recall_ci=interval(current, ref, "r5"),
            )
            results[scope][method] = stats
    return results


def generation(variant):
    prefix, label = TRIALS[variant]
    profiles = ("baseline", variant)
    results = {key: [] for key in profiles}
    for n, p in enumerate(load()[::3]):
        case = p.cases[0]
        row = json.loads((OUT / f"{prefix}-{n}.json").read_text())
        audit = json.loads((OUT / f"{label}-{n}.json").read_text())
        if (
            row["qid"] != case.id
            or digest(items(case, row["arms"]), audit["model"]) != audit["digest"]
        ):
            raise ValueError("Stale judgments")
        for profile in profiles:
            grades = [g for g in audit["grades"] if g["profile"] == profile]
            if len(grades) != len(row["arms"][profile]["answer"]["findings"]):
                raise ValueError("Incomplete grades")
            results[profile].append(
                {
                    "claims": len(grades),
                    "answered": int(bool(grades)),
                    "supported": sum(g["supported"] for g in grades),
                    "relevant": sum(g["relevant"] for g in grades),
                    "grounded": int(
                        any(g["supported"] and g["relevant"] for g in grades)
                    ),
                    "fully_supported": int(
                        bool(grades) and all(g["supported"] for g in grades)
                    ),
                }
            )

    def aggregate(rows):
        return {k: sum(r[k] for r in rows) for k in rows[0]}

    return {
        key: {
            "original": aggregate(rows[::2]),
            "additional": aggregate(rows[1::2]),
            "all": aggregate(rows),
        }
        for key, rows in results.items()
    }


if __name__ == "__main__":
    papers = load(96)
    summary = {
        name: retrieval(papers, start)
        for name, start in [("original", 0), ("additional", 48)]
    }
    summary["combined"] = retrieval(papers, 0, len(papers))
    summary["generation"] = {name: generation(name) for name in TRIALS}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    for method, arms in summary["generation"].items():
        print(method, {name: score["all"] for name, score in arms.items()})
