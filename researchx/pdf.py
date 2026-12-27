from io import BytesIO

from pypdf import PdfReader

from .domain import LibraryError


def read_pdf(data: bytes) -> list[str]:
    if len(data) > 30 * 1024**2 or b"%PDF-" not in data[:1024]:
        raise LibraryError("Choose a PDF of up to 30 MB.")
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise LibraryError("Unlock the PDF before importing.")
        if len(reader.pages) > 300:
            raise LibraryError("Split this PDF into files of at most 300 pages.")
        return [page.extract_text() or "" for page in reader.pages]
    except LibraryError:
        raise
    except Exception as exc:
        raise LibraryError("PDF parsing failed. Try exporting a fresh PDF.") from exc
