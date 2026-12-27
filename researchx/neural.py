"""Optional second stage for unbalanced, raw-question passage search."""

from math import isfinite

DEPTH = 16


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


def fused_order(logits):
    neural = sorted(range(len(logits)), key=logits.__getitem__, reverse=True)
    # Equal reciprocal rank fusion over neural and first-stage order.
    ranks = {idx: i for i, idx in enumerate(neural)}
    return sorted(
        range(len(logits)),
        key=lambda i: 1 / (21 + i) + 1 / (21 + ranks[i]),
        reverse=True,
    )


def rerank(model, question, docs):
    """Return a new list without mutating documents or their source metadata."""
    head = docs[:DEPTH]
    if len(head) < 2:
        return list(docs)
    logits = list(model.rerank(question, [d.page_content for d in head], batch_size=8))
    if len(logits) != len(head) or not all(map(isfinite, logits)):
        raise ValueError("Invalid cross-encoder output")
    return [head[i] for i in fused_order(logits)] + docs[DEPTH:]
