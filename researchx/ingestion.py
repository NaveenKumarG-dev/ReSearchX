from .chunking import Chunker
from .domain import Embedder, LibraryError, Paper, Store


def index_paper(
    key: str,
    name: str,
    pages: list[str],
    papers: dict[str, Paper],
    chunker: Chunker,
    model: Embedder,
    store: Store,
) -> Paper:
    if key in papers:
        return papers[key]
    if len(papers) >= 20:
        raise LibraryError(
            "The library holds 20 papers. Start a new library to continue."
        )
    chunks, skipped = chunker.split(pages)
    if any(p.name == name for p in papers.values()):
        name = f"{name} ({key[:8]})"
    vectors = model.embed([body for _, body in chunks], batch_size=32)
    store.insert(key, chunks, vectors)
    paper = Paper(key, name, len(pages), skipped, len(chunks))
    papers[key] = paper
    return paper
