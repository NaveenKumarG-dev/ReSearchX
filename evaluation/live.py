"""Opt-in, resumable Ask evaluation. Only QASPER data goes into prompts."""

import argparse
import json
import os
from dataclasses import asdict
from time import perf_counter

from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback

from .frozen import original
from .qasper import ROOT, load


class Trace:
    def __init__(self, library):
        self.library = library
        self.papers = library.papers
        self.pages = []
        self.queries = []

    def search(self, queries, *args, **kwargs):
        self.queries = queries
        docs = self.library.search(queries, *args, **kwargs)
        self.pages = [d.metadata["page"] for d in docs]
        return docs


def run(profile):
    load_dotenv()
    sample = load()[::6]
    path = ROOT / f"ask-{profile}.jsonl"
    done = (
        {json.loads(line)["qid"] for line in path.read_text().splitlines()}
        if path.exists()
        else set()
    )
    model = original().library.encoder()
    for paper in sample:
        case = paper.cases[0]
        if case.id in done:
            continue
        lib = original().library.Library(model)
        try:
            key = lib.add_pages(paper.id, paper.id, paper.pages).id
            trace = Trace(lib)
            options = {"context_limit": 6} if profile == "compact" else {}
            start = perf_counter()
            with get_usage_metadata_callback() as usage:
                # Preserve the original two review stages for paired replay.
                answer = original().assistant.analyze(
                    trace,
                    [key],
                    "Ask",
                    case.query,
                    post_filter=lambda answer, names: answer,
                    **options,
                )
            row = {
                "qid": case.id,
                "paper": paper.id,
                "profile": profile,
                "model": os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite",
                "seconds": perf_counter() - start,
                "usage": usage.usage_metadata,
                "pages": trace.pages,
                "queries": trace.queries,
                "gold": sorted(case.gold),
                "answer": asdict(answer),
            }
            with path.open("a") as f:
                print(json.dumps(row), file=f)
            print(
                paper.id,
                round(row["seconds"], 1),
                len(answer.findings),
                list(row["usage"]),
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - avoid logging API secrets
            print(paper.id, type(exc).__name__, flush=True)
        finally:
            lib.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=["baseline", "compact"])
    run(parser.parse_args().profile)
