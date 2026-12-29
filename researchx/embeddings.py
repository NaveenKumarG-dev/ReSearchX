"""Embedding factory with official query/passage prefixes and length-sorted batching."""

import os
from pathlib import Path

import numpy as np

BGE = "BAAI/bge-small-en-v1.5"
BGE_BASE = "BAAI/bge-base-en-v1.5"
NOMIC = "nomic-ai/nomic-embed-text-v1.5-Q"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

MODEL_PREFIXES: dict[str, tuple[str, str]] = {
    "BAAI/bge-small-en-v1.5": (_BGE_QUERY_PREFIX, ""),
    "BAAI/bge-base-en-v1.5": (_BGE_QUERY_PREFIX, ""),
    "BAAI/bge-large-en-v1.5": (_BGE_QUERY_PREFIX, ""),
    "nomic-ai/nomic-embed-text-v1.5": ("search_query: ", "search_document: "),
    "nomic-ai/nomic-embed-text-v1.5-Q": ("search_query: ", "search_document: "),
    "snowflake/snowflake-arctic-embed-s": (_BGE_QUERY_PREFIX, ""),
    "snowflake/snowflake-arctic-embed-m": (_BGE_QUERY_PREFIX, ""),
    "snowflake/snowflake-arctic-embed-m-long": (_BGE_QUERY_PREFIX, ""),
    "snowflake/snowflake-arctic-embed-l": (_BGE_QUERY_PREFIX, ""),
    "mixedbread-ai/mxbai-embed-large-v1": (_BGE_QUERY_PREFIX, ""),
}


def _normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0 and np.isfinite(norm):
        return arr / norm
    return arr


class PrefixedEncoder:
    """Wrap FastEmbed with model-specific prefixes, length-sorted batching and L2 norm."""

    def __init__(self, model, query_prefix: str = "", passage_prefix: str = ""):
        self.model = model
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix

    def embed(self, texts: list[str], *, batch_size: int = 32):
        if not texts:
            return []
        prefixed = (
            [self.passage_prefix + t for t in texts]
            if self.passage_prefix
            else list(texts)
        )
        # Sort by character length to cut padding overhead on CPU ONNX inference.
        order = sorted(range(len(prefixed)), key=lambda i: len(prefixed[i]))
        sorted_texts = [prefixed[i] for i in order]
        sorted_vecs = list(self.model.embed(sorted_texts, batch_size=batch_size))
        if len(sorted_vecs) != len(texts):
            raise ValueError("Embedding count mismatch")
        result = [None] * len(texts)
        for pos, vec in zip(order, sorted_vecs, strict=True):
            result[pos] = _normalize(vec)
        return result

    def query_embed(self, texts: list[str]):
        prefixed = (
            [self.query_prefix + t for t in texts] if self.query_prefix else list(texts)
        )
        return [_normalize(vec) for vec in self.model.query_embed(prefixed)]


CACHE_ROOT = Path(__file__).resolve().parent.parent / ".cache"


def find_model_info(cls, name: str) -> dict:
    """Look up a FastEmbed model descriptor, failing clearly if unsupported."""
    info = next(
        (item for item in cls.list_supported_models() if item["model"] == name),
        None,
    )
    if info is None:
        raise ValueError(f"Unsupported FastEmbed model: {name}")
    return info


def is_model_cached(cache: Path, info: dict) -> bool:
    """Return True only when a complete model snapshot exists locally."""
    repo = (info.get("sources") or {}).get("hf")
    if not repo:
        return False
    required = (
        info["model_file"],
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        *(info.get("additional_files") or ()),
    )
    for snapshot in cache.glob(f"models--{repo.replace('/', '--')}/snapshots/*"):
        if snapshot.is_dir() and all((snapshot / rel).is_file() for rel in required):
            return True
    return False


def encoder(
    name: str = BGE, *, threads: int | None = None, cache_dir: Path | None = None
):
    from fastembed import TextEmbedding

    cache = Path(cache_dir) if cache_dir is not None else CACHE_ROOT / "embed"
    info = find_model_info(TextEmbedding, name)
    cached = is_model_cached(cache, info)
    worker_threads = threads if threads is not None else min(8, os.cpu_count() or 4)
    raw = TextEmbedding(
        name,
        cache_dir=str(cache),
        threads=worker_threads,
        local_files_only=cached,
    )
    q_pref, d_pref = MODEL_PREFIXES.get(name, ("", ""))
    return PrefixedEncoder(raw, query_prefix=q_pref, passage_prefix=d_pref)
