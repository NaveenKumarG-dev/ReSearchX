"""Optional second stage cross-encoder reranking with length-sorted batching."""

import os
from math import isfinite, log1p, sqrt

DEPTH = 16
LEAD = 5
PRIOR_WEIGHT = 0.5
Z_ALPHA = 0.75

L6 = "Xenova/ms-marco-MiniLM-L-6-v2"
L12 = "Xenova/ms-marco-MiniLM-L-12-v2"


def cross_model(name: str = L6, *, threads: int | None = None, cache_dir=None):
    from pathlib import Path

    from fastembed.rerank.cross_encoder import TextCrossEncoder

    from .embeddings import CACHE_ROOT, find_model_info, is_model_cached

    cache = Path(cache_dir) if cache_dir is not None else CACHE_ROOT / "rank"
    info = find_model_info(TextCrossEncoder, name)
    cached = is_model_cached(cache, info)
    worker_threads = (
        threads
        if threads is not None
        else (4 if name == L6 else min(8, os.cpu_count() or 4))
    )
    return TextCrossEncoder(
        name,
        cache_dir=str(cache),
        threads=worker_threads,
        local_files_only=cached,
    )


def fused_order(logits):
    """Legacy reciprocal-rank fusion, retained for candidate selection and replay."""
    if not all(map(isfinite, logits)):
        raise ValueError("Invalid cross-encoder output")
    neural = sorted(range(len(logits)), key=logits.__getitem__, reverse=True)
    ranks = {idx: i for i, idx in enumerate(neural)}
    return sorted(
        range(len(logits)),
        key=lambda i: 1 / (21 + i) + 1 / (21 + ranks[i]),
        reverse=True,
    )


def search_order(logits):
    """Resolve the leading five fused ranks using score gaps and a hybrid prior."""
    if not all(map(isfinite, logits)):
        raise ValueError("Invalid cross-encoder output")
    order = fused_order(logits)
    order[:LEAD] = sorted(
        order[:LEAD],
        key=lambda i: logits[i] - PRIOR_WEIGHT * log1p(i),
        reverse=True,
    )
    return order


def _zscores(values: list[float]) -> list[float]:
    n = len(values)
    if n < 2:
        return [0.0] * n
    mu = sum(values) / n
    var = sum((v - mu) ** 2 for v in values) / n
    sd = sqrt(var)
    if sd < 1e-12:
        return [0.0] * n
    return [(v - mu) / sd for v in values]


def z_fusion_order(logits, *, alpha: float = Z_ALPHA):
    """Combine z-normalized cross-encoder logits with z-normalized log hybrid rank.

    Unlike rank-only RRF or frozen top-five ordering, this preserves cross-encoder
    confidence gaps and lets strongly relevant candidates below rank 5 reach top-5
    while still rewarding early hybrid agreement when logits are close.
    """
    if not all(map(isfinite, logits)):
        raise ValueError("Invalid cross-encoder output")
    if len(logits) < 2:
        return list(range(len(logits)))
    cross_z = _zscores(list(logits))
    prior_z = _zscores([-log1p(i) for i in range(len(logits))])
    blended = [
        alpha * cz + (1.0 - alpha) * pz for cz, pz in zip(cross_z, prior_z, strict=True)
    ]
    return sorted(range(len(logits)), key=lambda i: (-blended[i], i))


def rerank(model, question, docs, *, ordering=search_order, depth: int = DEPTH):
    """Return a new list without mutating documents or their source metadata."""
    if depth < 1:
        raise ValueError("Reranking depth must be positive")
    head = docs[:depth]
    if len(head) < 2:
        return list(docs)
    # Sort by text length to minimize padding during batched cross-encoder scoring.
    s_order = sorted(range(len(head)), key=lambda i: (len(head[i].page_content), i))
    sorted_texts = [head[i].page_content for i in s_order]
    sorted_logits = list(model.rerank(question, sorted_texts, batch_size=8))
    if len(sorted_logits) != len(head) or not all(map(isfinite, sorted_logits)):
        raise ValueError("Invalid cross-encoder output")
    logits = [0.0] * len(head)
    for orig_idx, value in zip(s_order, sorted_logits, strict=True):
        logits[orig_idx] = float(value)
    return [head[i] for i in ordering(logits)] + docs[depth:]
