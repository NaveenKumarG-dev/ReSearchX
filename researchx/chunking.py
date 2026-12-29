import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .domain import LibraryError
from .typography import PDF_TRANSLATION

_NUMBERED_HEADING_RE = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2}){0,2}\.?|[IVX]{1,4}\.)\s+([A-Z][A-Za-z0-9 ,:&/\-()]{2,70})$"
)
_KNOWN_HEADINGS = frozenset(
    {
        "abstract",
        "introduction",
        "background",
        "related work",
        "literature review",
        "methodology",
        "method",
        "methods",
        "approach",
        "proposed method",
        "model",
        "architecture",
        "experiments",
        "experimental setup",
        "evaluation",
        "datasets",
        "dataset",
        "data",
        "results",
        "analysis",
        "discussion",
        "limitations",
        "conclusion",
        "conclusions",
        "future work",
        "ablation study",
        "error analysis",
        "acknowledgments",
        "acknowledgements",
        "references",
        "appendix",
    }
)


def normalize_page(raw: str) -> str:
    """Normalize ligatures, whitespace and line-end hyphenation for stored passages."""
    text = raw.translate(PDF_TRANSLATION).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=[a-z])", "", text)
    return re.sub(r"[^\S\n]+", " ", text).strip()


def _detect_heading(line: str) -> str | None:
    s = line.strip()
    if not s or len(s) > 80 or s.endswith((".", ";", ",", "?", "!")):
        return None
    if s.lower() in _KNOWN_HEADINGS:
        return s
    match = _NUMBERED_HEADING_RE.match(s)
    if match:
        title = match.group(1).strip()
        words = title.split()
        if len(words) <= 10:
            return s
    return None


@dataclass(frozen=True)
class Chunker:
    size: int = 1050
    overlap: int = 160
    max_chunks: int = 1500

    def split(self, pages: list[str]):
        chunks, _, skipped = self.split_with_context(
            pages, sections=None, detect_headings=False
        )
        return chunks, skipped

    def split_with_context(
        self,
        pages: list[str],
        sections: list[str] | None = None,
        *,
        detect_headings: bool = True,
    ):
        """Return ``(chunks, index_texts, skipped)``.

        ``chunks`` stores ``(page_number, normalized_text)`` for citation resolution.
        ``index_texts`` optionally prepends ``[Section] `` for embedding & BM25 only.
        """
        if not 0 <= self.overlap < self.size:
            raise ValueError("Overlap must be nonnegative and smaller than chunk size")
        if sections is not None and len(sections) != len(pages):
            raise ValueError("sections length must match pages length")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.size,
            chunk_overlap=self.overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks: list[tuple[int, str]] = []
        index_texts: list[str] = []
        skipped: list[int] = []
        active_heading = ""
        for number, raw in enumerate(pages, 1):
            clean = normalize_page(raw)
            if not clean:
                skipped.append(number)
                continue
            if sections is not None:
                active_heading = sections[number - 1].strip()
            # Split at heading boundaries before applying overlap. No prefix can
            # leak backwards. The final heading carries over to the next page.
            blocks = [(active_heading, [])]
            for line in clean.splitlines():
                if (
                    sections is None
                    and detect_headings
                    and (heading := _detect_heading(line))
                ):
                    active_heading = heading
                    blocks.append((heading, []))
                blocks[-1][1].append(line)
            for heading, lines in blocks:
                for part in splitter.split_text("\n".join(lines)):
                    body = " ".join(part.split())
                    if body:
                        chunks.append((number, body))
                        index_texts.append(f"[{heading}] {body}" if heading else body)
                        if len(chunks) > self.max_chunks:
                            raise LibraryError(
                                "Too much text. Split the PDF and try again."
                            )
        if not chunks:
            raise LibraryError(
                "No readable text. Run OCR before importing scanned pages."
            )
        return chunks, index_texts, tuple(skipped)
