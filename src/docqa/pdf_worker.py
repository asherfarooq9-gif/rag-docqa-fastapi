"""Child-process PDF extraction (run via `python -I -m docqa.pdf_worker`).

PDF bytes arrive on stdin; one JSON object leaves on stdout. Running pypdf out of process
lets the parent enforce what an in-process call cannot: a wall-clock timeout (the child is
killed) and a hard address-space limit (set here, before any untrusted byte is parsed).
Only stdlib and pypdf are imported so start-up stays cheap.
"""

import json
import sys
from io import BytesIO


def extract(data: bytes, max_pages: int, max_chars: int) -> dict[str, object]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            return {"error": "Encrypted PDFs are not supported."}
        total = len(reader.pages)
        if total > max_pages:
            return {"error": f"PDF has more than {max_pages} pages."}
        pages: list[list[object]] = []
        chars = 0
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            chars += len(text)
            if chars > max_chars:
                return {"error": f"PDF text exceeds the {max_chars} character limit."}
            if text:
                pages.append([number, text])
    except (PyPdfError, ValueError, KeyError, OSError, RecursionError, MemoryError) as exc:
        # pypdf raises a zoo of exception types on malformed input.
        return {"error": f"Could not read PDF: {type(exc).__name__}: {exc}"[:300]}
    return {"pages": pages, "num_pages": total}


def main(argv: list[str]) -> int:
    max_pages, max_chars, memory_mb = (int(a) for a in argv[1:4])
    try:
        import resource

        limit = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ImportError, ValueError, OSError):  # non-POSIX: the timeout still applies
        pass
    data = sys.stdin.buffer.read()
    sys.stdout.write(json.dumps(extract(data, max_pages, max_chars)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
