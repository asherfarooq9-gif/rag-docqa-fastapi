"""Upload validation. We never write the client's file to disk under the client's
name, so path traversal is impossible by construction; we still sanitise the
display name because it is echoed back in API responses and citations."""

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from docqa.errors import UnprocessableDocument, UnsupportedFileType, UploadTooLarge

ALLOWED = {".pdf": "pdf", ".txt": "txt", ".md": "md"}
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_UNSAFE_RE = re.compile(r"[^\w.\- ]")
_MAX_NAME = 120


@dataclass(frozen=True)
class ValidatedUpload:
    filename: str
    kind: str  # "pdf" | "txt" | "md"
    content_type: str


def safe_filename(raw: str | None) -> str:
    """Strip directories (both separators), control chars and odd symbols; cap length."""
    name = (raw or "").replace("\\", "/")
    name = PurePosixPath(name).name
    name = _CONTROL_RE.sub("", name)
    name = _UNSAFE_RE.sub("_", name).strip(" .")
    if len(name) > _MAX_NAME:
        stem, dot, ext = name.rpartition(".")
        # Truncate the stem, never the extension (it decides the file type).
        name = (
            f"{stem[: _MAX_NAME - len(ext) - 1]}.{ext}"
            if dot and len(ext) < 16
            else name[:_MAX_NAME]
        )
    return name.rstrip(" .")


def validate_upload(raw_name: str | None, data: bytes, max_bytes: int) -> ValidatedUpload:
    name = safe_filename(raw_name)
    if not name:
        raise UnsupportedFileType("A filename is required.")
    ext = PurePosixPath(name).suffix.lower()
    kind = ALLOWED.get(ext)
    if kind is None:
        raise UnsupportedFileType(f"Unsupported file type '{ext}'. Allowed: .pdf, .txt, .md")
    if len(data) > max_bytes:
        raise UploadTooLarge(f"File exceeds the {max_bytes} byte limit.")
    if not data:
        raise UnprocessableDocument("File is empty.")
    # Do not trust the extension or the client's Content-Type: sniff the bytes.
    if kind == "pdf":
        if not data.lstrip()[:5] == b"%PDF-":
            raise UnsupportedFileType("File does not look like a PDF.")
        return ValidatedUpload(name, kind, "application/pdf")
    if b"\x00" in data:
        raise UnsupportedFileType("Binary content is not allowed in text uploads.")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UnsupportedFileType("Text files must be UTF-8 encoded.") from exc
    return ValidatedUpload(name, kind, "text/markdown" if kind == "md" else "text/plain")
