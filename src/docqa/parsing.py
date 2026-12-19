"""Turn raw bytes into located text segments (page for PDFs, heading path for Markdown)."""

import json
import logging
import re
import subprocess  # nosec B404  # used only to run our own PDF worker
import sys
from dataclasses import dataclass

from docqa.errors import ConfigError, UnprocessableDocument
from docqa.models import Segment

log = logging.getLogger(__name__)

# Deliberately simple: a lazy group followed by optional trailers backtracks cubically on
# long whitespace runs. The closing "#" sequence is stripped in _heading() instead.
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(\S.*)$")
_CLOSING_RE = re.compile(r"(?:^|[ \t])#+$")


@dataclass(frozen=True)
class ParsedDocument:
    segments: list[Segment]
    num_pages: int | None


@dataclass(frozen=True)
class PdfLimits:
    max_pages: int = 300
    max_chars: int = 2_000_000  # extracted text, summed over all pages
    timeout_s: float = 30.0  # wall clock for the whole extraction
    memory_mb: int = 1024  # address-space cap for the worker process


# Overridable in tests; `-I` ignores PYTHONPATH/user site so only the installed package loads.
_WORKER_CMD = [sys.executable, "-I", "-m", "docqa.pdf_worker"]


def parse_pdf(data: bytes, limits: PdfLimits) -> ParsedDocument:
    """Extract text in a child process bounded by time, memory and output size, so a
    decompression bomb or pathological PDF costs one killed process, not the service."""
    args = [*_WORKER_CMD, str(limits.max_pages), str(limits.max_chars), str(limits.memory_mb)]
    try:
        proc = subprocess.run(  # noqa: S603  # nosec B603  # fixed argv: own interpreter+module
            args, input=data, capture_output=True, timeout=limits.timeout_s, check=False
        )
    except subprocess.TimeoutExpired as exc:  # run() kills the child before raising
        raise UnprocessableDocument(
            f"PDF extraction exceeded the {limits.timeout_s:g}s time limit."
        ) from exc
    except OSError as exc:
        raise ConfigError(f"Could not start the PDF worker: {exc}") from exc
    try:
        result = json.loads(proc.stdout)
    except ValueError:
        stderr = proc.stderr.decode("utf-8", "replace")[-500:]
        if proc.returncode < 0 or "MemoryError" in stderr:
            # Killed by a signal or out of address space: the PDF hit our limits.
            raise UnprocessableDocument(
                "PDF could not be processed within the resource limits."
            ) from None
        # Anything else is a broken deployment (worker cannot import, unexpected exception):
        # surface it as a server error and log the evidence instead of blaming the upload.
        log.error("pdf worker failed", extra={"ctx": {"rc": proc.returncode, "stderr": stderr}})
        raise ConfigError("The PDF worker failed to run.") from None
    if "error" in result:
        raise UnprocessableDocument(str(result["error"]))
    segments = [Segment(text=text, page=number) for number, text in result["pages"]]
    if not segments:
        raise UnprocessableDocument(
            "PDF contains no extractable text (scanned? OCR not supported)."
        )
    return ParsedDocument(segments, int(result["num_pages"]))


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


def parse_document(kind: str, data: bytes, pdf: PdfLimits | int) -> ParsedDocument:
    if kind == "pdf":
        return parse_pdf(data, PdfLimits(max_pages=pdf) if isinstance(pdf, int) else pdf)
    if kind == "md":
        return parse_markdown(data)
    return parse_text(data)
