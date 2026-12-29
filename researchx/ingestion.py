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
    *,
    sections: list[str] | None = None,
    detect_headings: bool = False,
) -> Paper:
    if key in papers:
        return papers[key]
    if len(papers) >= 20:
        raise LibraryError(
            "The library holds 20 papers. Start a new library to continue."
        )
    if hasattr(chunker, "split_with_context"):
        chunks, index_texts, skipped = chunker.split_with_context(
            pages, sections=sections, detect_headings=detect_headings
        )
    else:
        chunks, skipped = chunker.split(pages)
        index_texts = [body for _, body in chunks]
    name = (
        " ".join(
            "".join(
                ch if ord(ch) >= 32 and ord(ch) != 127 else " " for ch in name
            ).split()
        )
        or f"paper-{key[:8]}.pdf"
    )
    existing_names = {p.name for p in papers.values()}
    if name in existing_names:
        candidate = f"{name} ({key[:8]})"
        suffix = 2
        while candidate in existing_names:
            candidate = f"{name} ({key[:8]}-{suffix})"
            suffix += 1
        name = candidate
    vectors = model.embed(index_texts, batch_size=32)
    if hasattr(store, "insert_contextual"):
        store.insert_contextual(key, chunks, vectors, index_texts=index_texts)
    else:
        store.insert(key, chunks, vectors)
    paper = Paper(key, name, len(pages), skipped, len(chunks))
    papers[key] = paper
    return paper
