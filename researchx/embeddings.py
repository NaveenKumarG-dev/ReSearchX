from pathlib import Path

BGE = "BAAI/bge-small-en-v1.5"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"


def encoder(name=BGE):
    from fastembed import TextEmbedding

    cache = Path(".cache/embed")
    info = next(
        item for item in TextEmbedding.list_supported_models() if item["model"] == name
    )
    repo = info["sources"].get("hf")
    cached = repo and any(
        cache.glob(
            f"models--{repo.replace('/', '--')}/snapshots/*/{info['model_file']}"
        )
    )
    return TextEmbedding(
        name, cache_dir=str(cache), threads=4, local_files_only=bool(cached)
    )
