"""Regression tests for issues found in the security/code review."""

import time

from docqa.parsing import parse_markdown


def test_markdown_heading_parse_is_linear() -> None:
    start = time.perf_counter()
    parse_markdown(("# a" + " " * 1500 + "b\ntext\n").encode())
    assert time.perf_counter() - start < 0.5


def test_markdown_heading_edge_cases() -> None:
    doc = parse_markdown(b"## Title ##   \nbody\n#nospace\n")
    assert doc.segments[0].section == "Title"
    assert "#nospace" in doc.segments[0].text
