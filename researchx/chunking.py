import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .domain import LibraryError


@dataclass(frozen=True)
class Chunker:
    size: int = 1050
    overlap: int = 160

    def split(self, pages: list[str]):
        if not 0 <= self.overlap < self.size:
            raise ValueError("Overlap must be nonnegative and smaller than chunk size")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.size,
            chunk_overlap=self.overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = []
        skipped = []
        for number, raw in enumerate(pages, 1):
            clean = re.sub(r"(?<=\w)-\n(?=[a-z])", "", raw)
            clean = re.sub(r"[^\S\n]+", " ", clean).strip()
            if not clean:
                skipped.append(number)
            chunks.extend(
                (number, " ".join(c.split())) for c in splitter.split_text(clean)
            )
            if len(chunks) > 1500:
                raise LibraryError("Too much text. Split the PDF and try again.")
        if not chunks:
            raise LibraryError(
                "No readable text. Run OCR before importing scanned pages."
            )
        return chunks, tuple(skipped)
