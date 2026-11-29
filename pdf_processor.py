"""Extract text from a PDF and split it into overlapping chunks."""


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be read or has no usable text."""


def extract_pages(file_bytes):
    """Return a list of {page_number, text} from PDF bytes.

    Page numbers start at 1 so they match the page numbers a reader sees.
    """
    if not file_bytes:
        raise PDFProcessingError("The uploaded file is empty.")

    try:
        import pymupdf
    except ImportError as exc:
        raise PDFProcessingError(
            "PyMuPDF is not installed. Run: pip install -r requirements.txt"
        ) from exc

    try:
        document = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFProcessingError(
            "This file could not be opened as a PDF. Please upload a valid PDF."
        ) from exc

    if document.page_count == 0:
        document.close()
        raise PDFProcessingError("The PDF has no pages.")

    pages = []
    try:
        for page in document:
            text = page.get_text("text") or ""
            pages.append(
                {
                    "page_number": page.number + 1,
                    "text": text.strip(),
                }
            )
    except Exception as exc:
        raise PDFProcessingError(f"Could not extract text from the PDF: {exc}") from exc
    finally:
        document.close()

    if not any(page["text"] for page in pages):
        raise PDFProcessingError(
            "No text was found in this PDF. It may contain only scanned images. "
            "Please upload a PDF with selectable text."
        )
    return pages


def chunk_pages(pages, filename, chunk_size=700, overlap=100):
    """Split page text into chunks of about `chunk_size` characters.

    Each chunk keeps the source filename and page number.
    The next chunk starts `overlap` characters before the previous one ended,
    so a sentence cut at the boundary still appears in the next chunk.
    """
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be zero or more, and smaller than the chunk size.")
    if not filename:
        raise ValueError("A filename is required for chunk metadata.")

    chunks = []
    for page in pages:
        text = (page.get("text") or "").strip()
        if not text:
            continue

        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                chunks.append(
                    {
                        "text": piece,
                        "page_number": page["page_number"],
                        "filename": filename,
                    }
                )
            if end >= len(text):
                break
            next_start = end - overlap
            if next_start <= start:
                break
            start = next_start

    if not chunks:
        raise PDFProcessingError("The PDF text could not be split into chunks.")
    return chunks
