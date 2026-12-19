"""Turn raw bytes into located text segments (page for PDFs, heading path for Markdown)."""

import re
from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from docqa.errors import UnprocessableDocument
from docqa.models import Segment

# Deliberately simple: a lazy group followed by optional trailers backtracks cubically on
# long whitespace runs. The closing "#" sequence is stripped in _heading() instead.
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(\S.*)$")
_CLOSING_RE = re.compile(r"(?:^|[ \t])#+$")


@dataclass(frozen=True)
class ParsedDocument:
    segments: list[Segment]
    num_pages: int | None


def parse_pdf(data: bytes, max_pages: int) -> ParsedDocument:
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise UnprocessableDocument("Encrypted PDFs are not supported.")
        if len(reader.pages) > max_pages:
            raise UnprocessableDocument(f"PDF has more than {max_pages} pages.")
        segments = [
            Segment(text=text, page=number)
            for number, page in enumerate(reader.pages, start=1)
            if (text := (page.extract_text() or "").strip())
        ]
        total = len(reader.pages)
    except UnprocessableDocument:
        raise
    except (PyPdfError, ValueError, KeyError, OSError, RecursionError) as exc:
        # pypdf raises a zoo of exception types on malformed input.
        raise UnprocessableDocument(f"Could not read PDF: {exc}") from exc
    if not segments:
        raise UnprocessableDocument(
            "PDF contains no extractable text (scanned? OCR not supported)."
        )
    return ParsedDocument(segments, total)


def parse_text(data: bytes) -> ParsedDocument:
    text = data.decode("utf-8").strip()
    if not text:
        raise UnprocessableDocument("Document contains no text.")
    return ParsedDocument([Segment(text=text)], None)


def _heading(line: str) -> tuple[int, str] | None:
    match = _HEADING_RE.match(line)
    if not match:
        return None
    title = _CLOSING_RE.sub("", match.group(2).rstrip()).rstrip()
    return (len(match.group(1)), title) if title else None


def parse_markdown(data: bytes) -> ParsedDocument:
    """Split on headings so each chunk can cite the section it came from."""
    segments: list[Segment] = []
    path: list[tuple[int, str]] = []
    buf: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            section = " > ".join(title for _, title in path) or None
            segments.append(Segment(text=body, section=section))
        buf.clear()

    for line in data.decode("utf-8").splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        heading = None if in_fence else _heading(line)
        if heading:
            flush()
            level, title = heading
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, title))
        else:
            buf.append(line)
    flush()
    if not segments:
        raise UnprocessableDocument("Document contains no text.")
    return ParsedDocument(segments, None)


def parse_document(kind: str, data: bytes, max_pdf_pages: int) -> ParsedDocument:
    if kind == "pdf":
        return parse_pdf(data, max_pdf_pages)
    if kind == "md":
        return parse_markdown(data)
    return parse_text(data)
