import pytest

from docqa.errors import UnprocessableDocument, UnsupportedFileType, UploadTooLarge
from docqa.parsing import parse_document, parse_markdown
from docqa.uploads import safe_filename, validate_upload
from tests.conftest import make_pdf


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/passwd", "passwd"),
        ("..\\..\\windows\\sys.txt", "sys.txt"),
        ("report<script>.pdf", "report_script_.pdf"),
        ("a\x00b\n.txt", "ab.txt"),
        ("   ", ""),
        (None, ""),
    ],
)
def test_safe_filename(raw: str | None, expected: str) -> None:
    assert safe_filename(raw) == expected


def test_safe_filename_length_cap() -> None:
    assert len(safe_filename("a" * 500 + ".txt")) <= 120


def test_rejects_unknown_extension() -> None:
    with pytest.raises(UnsupportedFileType):
        validate_upload("x.exe", b"hello", 100)


def test_rejects_oversize() -> None:
    with pytest.raises(UploadTooLarge):
        validate_upload("x.txt", b"a" * 11, 10)


def test_rejects_fake_pdf() -> None:
    with pytest.raises(UnsupportedFileType):
        validate_upload("x.pdf", b"not a pdf", 100)


def test_rejects_binary_text_and_bad_encoding() -> None:
    with pytest.raises(UnsupportedFileType):
        validate_upload("x.txt", b"ab\x00cd", 100)
    with pytest.raises(UnsupportedFileType):
        validate_upload("x.txt", b"\xff\xfe\xfa", 100)


def test_rejects_empty() -> None:
    with pytest.raises(UnprocessableDocument):
        validate_upload("x.txt", b"", 100)


def test_pdf_pages_are_tracked() -> None:
    parsed = parse_document("pdf", make_pdf(["First page text.", "Second page text."]), 10)
    assert parsed.num_pages == 2
    assert [s.page for s in parsed.segments] == [1, 2]


def test_pdf_page_limit() -> None:
    with pytest.raises(UnprocessableDocument):
        parse_document("pdf", make_pdf(["a", "b", "c"]), 2)


def test_corrupt_pdf() -> None:
    with pytest.raises(UnprocessableDocument):
        parse_document("pdf", b"%PDF-1.4 garbage garbage", 10)


def test_markdown_sections_form_a_path() -> None:
    md = b"# Top\nintro\n## Sub\nbody text\n```\n# not a heading\n```\n# Next\nmore"
    segs = parse_markdown(md).segments
    assert [s.section for s in segs] == ["Top", "Top > Sub", "Next"]
    assert "# not a heading" in segs[1].text
