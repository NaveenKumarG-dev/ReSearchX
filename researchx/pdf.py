from io import BytesIO

from pypdf import PdfReader

from .domain import LibraryError

MAX_EXTRACTED_CHARS = 2_000_000


def read_pdf(data: bytes) -> list[str]:
    if len(data) > 30 * 1024**2:
        raise LibraryError("Choose a PDF of up to 30 MB.")
    if not data[:1024].lstrip().startswith(b"%PDF-"):
        raise LibraryError("Choose a valid PDF file.")
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise LibraryError("Unlock the PDF before importing.")
        if len(reader.pages) > 300:
            raise LibraryError("Split this PDF into files of at most 300 pages.")
        pages: list[str] = []
        total_chars = 0
        for page in reader.pages:
            text = page.extract_text() or ""
            total_chars += len(text)
            if total_chars > MAX_EXTRACTED_CHARS:
                raise LibraryError("Too much text. Split the PDF and try again.")
            pages.append(text)
        return pages
    except LibraryError:
        raise
    except Exception as exc:
        raise LibraryError("PDF parsing failed. Try exporting a fresh PDF.") from exc
