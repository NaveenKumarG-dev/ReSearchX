"""Validate paired runs and export aggregate metrics to ignored local storage."""

import json
from dataclasses import asdict
from statistics import mean, median

import numpy as np

from researchx.verification import percentages_supported

from .judge import digest, items, read
from .qasper import ROOT, SEED, load
from .search import historical_indexes


def interval(rows, ref, key="ndcg10"):
    """Paired bootstrap over four-paper groups, retaining question weighting."""
    groups = sorted({r["group"] for r in rows})
    base = {r["qid"]: r[key] for r in ref}
    differences = [
        [r[key] - base[r["qid"]] for r in rows if r["group"] == g] for g in groups
    ]
    samples = np.random.default_rng(SEED).integers(
        len(groups), size=(5000, len(groups))
    )
    ratios = np.array(list(map(sum, differences)))[samples].sum(1) / np.array(
        list(map(len, differences))
    )[samples].sum(1)
    return np.quantile(ratios, [0.025, 0.975]).tolist()


def retrieval(papers):
    by_method = {}
    costs = {}
    for index, (model, chunker, strategies) in historical_indexes().items():
        records = []
        for i in range(0, len(papers), 4):
            record = json.loads((ROOT / f"search-{index}-{i}.json").read_text())
            if (
                record["embedding"] != model
                or record["chunks"] != asdict(chunker)
                or record["strategies"] != {k: asdict(v) for k, v in strategies.items()}
            ):
                raise ValueError(
                    "Configuration mismatch. Start with clean search files."
                )
            expected = {
                (c.id, p.id, m, t)
                for p in papers[i : i + 4]
                for c in p.cases
                for m in strategies
                for t in ["single", "pool"]
            }
            actual = {
                (r["qid"], r["paper"], r["method"], r["task"]) for r in record["rows"]
            }
            if expected != actual or len(actual) != len(record["rows"]):
                raise ValueError("Missing, stale or duplicate results")
            for r in record["rows"]:
                by_method.setdefault((r["method"], r["task"]), []).append(
                    r | {"group": i}
                )
            records.append(record)
        costs[index] = {
            k: sum(r[k] for r in records) for k in ["index_seconds", "passages"]
        }
    original = ROOT / "original.jsonl"
    if original.exists():
        ranks = {
            (r["qid"], r["task"]): r["ranking"]
            for r in map(json.loads, original.read_text().splitlines())
        }
        if any(
            r["ranking"] != ranks[r["qid"], t]
            for (m, t), rows in by_method.items()
            if m == "baseline"
            for r in rows
        ):
            raise ValueError("Baseline ranking mismatch")
    results = {}
    for (method, task), rows in by_method.items():
        stats = {
            key: mean(r[key] for r in rows)
            for key in ["p1", "p5", "r5", "mrr10", "ndcg10", "r10"]
        }
        stats["ms"] = median(r["ms"] for r in rows)
        stats["ci"] = interval(rows, by_method["baseline", task])
        results.setdefault(task, {})[method] = stats
    return {"index": costs, "retrieval": results}


def context(row):
    gold = set(row["gold"])
    hits = len(gold.intersection(row["pages"]))
    return hits / max(1, len(row["pages"])), hits / len(gold)


def generation(papers):
    runs = {p: read(p) for p in ["baseline", "compact"]}
    scores = {p: [] for p in runs}
    judge_tokens = 0
    for paper in papers[::6]:
        case = paper.cases[0]
        rows = {k: v[case.id] for k, v in runs.items()}
        grade = json.loads((ROOT / f"grade-{case.id}.json").read_text())
        if grade["digest"] != digest(items(case, rows), grade["model"]):
            raise ValueError("Run the judge again for these answers")
        judge_tokens += sum(u["total_tokens"] for u in grade["usage"].values())
        for profile, row in rows.items():
            grades = [g for g in grade["grades"] if g["profile"] == profile]
            found = row["answer"]["findings"]
            if len(grades) != len(found) or not row["usage"]:
                raise ValueError("Incomplete live results")
            cp, cr = context(row)
            removed = [
                g
                for g in grades
                if not percentages_supported(
                    found[g["index"]]["statement"],
                    [s["quote"] for s in found[g["index"]]["sources"]],
                )
            ]
            tokens = {
                k: sum(u[k] for u in row["usage"].values())
                for k in ["input_tokens", "output_tokens", "total_tokens"]
            }
            scores[profile].append(
                {
                    "paper": paper.id,
                    "seconds": row["seconds"],
                    "precision": cp,
                    "recall": cr,
                    "findings": len(found),
                    "rejected": row["answer"]["rejected"],
                    "supported": sum(g["supported"] for g in grades),
                    "relevant": sum(g["relevant"] for g in grades),
                    "removed": len(removed),
                    "removed_supported": sum(g["supported"] for g in removed),
                    **tokens,
                }
            )
    return {"ask": scores, "judge_tokens": judge_tokens}


if __name__ == "__main__":
    papers = load()
    result = retrieval(papers)
    if (ROOT / "ask-baseline.jsonl").exists():
        result.update(generation(papers))
    (ROOT / "summary.json").write_text(json.dumps(result, indent=2))
    print("Saved data/summary.json")
