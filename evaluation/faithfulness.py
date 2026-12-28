"""End-to-end paired Ask sample. Use a new directory for each experiment."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback

from researchx import assistant, library

from .frozen import original
from .judge import digest, grade, grader, items
from .live import Trace
from .metrics import metrics as retrieval_metrics
from .qasper import ROOT, load
from .trace_search import save


def sample():
    return [p for p in load(280)[224:] if p.cases][::3][:16]


def ask(package, embedding, agent, paper, case):
    lib = package.Library(embedding)
    try:
        lib.add_pages(paper.id, paper.id, paper.pages)
        trace = Trace(lib)
        start = perf_counter()
        with get_usage_metadata_callback() as usage:
            answer = agent.analyze(trace, [paper.id], "Ask", case.query)
        return {
            "answer": asdict(answer),
            "seconds": perf_counter() - start,
            "usage": usage.usage_metadata,
            "pages": trace.pages,
            "queries": trace.queries,
            "qid": case.id,
            "paper": paper.id,
            "model": os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
        }
    finally:
        lib.close()


def run(output, resume=False):
    load_dotenv()
    output.mkdir(parents=True, exist_ok=resume)
    old, agent = original().library, original().assistant
    arms = {
        "before": (old, old.encoder(), agent),
        "after": (library, library.encoder(), assistant),
    }
    name, judge = grader()
    for i, p in enumerate(sample()):
        case = p.cases[0]
        rows = {}
        for key in list(arms)[:: 1 if i % 2 == 0 else -1]:
            path = output / f"{i}-{key}.json"
            if path.exists():
                row = json.loads(path.read_text())
                if row["qid"] != case.id or row["model"] != os.getenv(
                    "GEMINI_MODEL", "gemini-3.1-flash-lite"
                ):
                    raise ValueError("Stale answer")
            else:
                row = ask(*arms[key], p, case)
                save(path, row)
            rows[key] = row
        audit = output / f"{i}-audit.json"
        if audit.exists():
            if json.loads(audit.read_text())["digest"] != digest(
                items(case, rows), name
            ):
                raise ValueError("Stale audit")
        else:
            grade(case, rows, audit, name, judge)


def summarize(output):
    totals = {}
    papers = sample()
    models = set()
    judges = set()
    for i, p in enumerate(papers):
        case = p.cases[0]
        keys = ["before", "after"][:: 1 if i % 2 == 0 else -1]
        rows = {
            key: json.loads((output / f"{i}-{key}.json").read_text()) for key in keys
        }
        audit = json.loads((output / f"{i}-audit.json").read_text())
        if digest(items(case, rows), audit["model"]) != audit["digest"]:
            raise ValueError("Stale grades")
        judges.add(audit["model"])
        if len(audit["grades"]) != len(items(case, rows)):
            raise ValueError("Unexpected grade count")
        for key, row in rows.items():
            models.add(row["model"])
            package = original().library if key == "before" else library
            passages = set(package.Chunker().split(p.pages)[0])
            grades = [g for g in audit["grades"] if g["profile"] == key]
            findings = row["answer"]["findings"]
            if row["qid"] != case.id or sorted(g["index"] for g in grades) != list(
                range(len(findings))
            ):
                raise ValueError("Mismatched claims")
            if any(
                not f["sources"]
                or any(
                    s["name"] != p.id
                    or s["page"] not in row["pages"]
                    or not s["quote"]
                    or s["quote"] not in s["passage"]
                    or (s["page"], s["passage"]) not in passages
                    for s in f["sources"]
                )
                for f in findings
            ):
                raise ValueError("Invalid citation")
            metrics = {
                "claims": len(grades),
                "supported": sum(g["supported"] for g in grades),
                "relevant": sum(g["relevant"] for g in grades),
                "answered": int(bool(grades)),
                "full": int(bool(grades) and all(g["supported"] for g in grades)),
                "grounded": int(any(g["supported"] and g["relevant"] for g in grades)),
                "citations": sum(len(f["sources"]) for f in findings),
                "rejected": row["answer"]["rejected"],
                **retrieval_metrics(row["pages"], case.gold, 14),
                "tokens": sum(m["total_tokens"] for m in row["usage"].values()),
                "seconds": row["seconds"],
            }
            total = totals.setdefault(key, {})
            for metric, value in metrics.items():
                total[metric] = total.get(metric, 0) + value
    if len(models) != 1 or len(judges) != 1:
        raise ValueError("Mixed model revisions")
    for arm, counts in totals.items():
        for key in ("p14", "r14", "mrr14", "ndcg14", "seconds", "tokens"):
            counts[key] /= len(papers)
        print(arm, len(papers), models, judges, counts)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "ask-comparison")
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse partial results from this same revision",
    )
    args = parser.parse_args()
    if args.live:
        try:
            run(args.output, args.resume)
        except Exception as exc:  # noqa: BLE001
            # Never print provider exceptions that could expose credentials.
            status = getattr(exc, "code", None)
            reason = f"HTTP {status}" if isinstance(status, int) else type(exc).__name__
            raise SystemExit(reason) from None
    summarize(args.output)
