"""Rerank the same top sixteen text chunks, preserving the tail."""

import json
from time import perf_counter

from .challenge import OUT
from .qasper import load
from .search import score


def cross_model():
    from pathlib import Path

    from fastembed.rerank.cross_encoder import TextCrossEncoder

    cache = Path(".cache/rank")
    cached = any(
        cache.glob("models--Xenova--ms-marco-MiniLM-L-6-v2/snapshots/*/onnx/model.onnx")
    )
    return TextCrossEncoder(
        "Xenova/ms-marco-MiniLM-L-6-v2",
        cache_dir=str(cache),
        threads=4,
        local_files_only=cached,
    )


def order(logits, fuse=False):
    neural = sorted(range(len(logits)), key=logits.__getitem__, reverse=True)
    if not fuse:
        return neural
    # Equal reciprocal rank fusion over neural and first-stage order.
    ranks = {idx: i for i, idx in enumerate(neural)}
    return sorted(
        range(len(logits)),
        key=lambda i: 1 / (21 + i) + 1 / (21 + ranks[i]),
        reverse=True,
    )


def run():
    papers = load(96)
    cases = {case.id: case for paper in papers for case in paper.cases}
    model = cross_model()
    for i in range(0, len(papers), 4):
        path = OUT / f"rerank-{i}.json"
        if path.exists():
            continue
        rows = []
        for row in json.loads((OUT / f"batch-{i}.json").read_text()):
            if row["method"] != "baseline":
                continue
            case = cases[row["qid"]]
            texts = row.pop("texts")
            start = perf_counter()
            logits = list(model.rerank(case.query, texts, batch_size=8))
            ms = row["ms"] + (perf_counter() - start) * 1000
            if len(logits) != len(texts):
                raise ValueError("Incomplete scores")
            for method in ["cross", "fusion"]:
                indices = order(logits, method == "fusion")
                ranking = [row["ranking"][j] for j in indices] + row["ranking"][
                    len(indices) :
                ]
                new = row | {"ranking": ranking, "method": method, "ms": ms}
                rows.append(new | score(new, case))
        path.write_text(json.dumps(rows))
        print(i, flush=True)


if __name__ == "__main__":
    run()
