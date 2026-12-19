"""Regression tests for issues found in the security/code review."""

from pathlib import Path

import pytest
from rag_eval.metrics.lexical import context_scores

ROOT = Path(__file__).resolve().parent.parent


def test_empty_or_stopword_only_context_is_not_a_match():
    gold = ["The hub has two ethernet ports"]
    assert context_scores(["", "the a"], gold) == (0.0, 0.0)


def test_empty_or_stopword_only_context_is_not_a_match():
    gold = ["The hub has two ethernet ports"]
    assert context_scores(["", "the a"], gold) == (0.0, 0.0)


def test_empty_or_stopword_only_context_is_not_a_match():
    gold = ["The hub has two ethernet ports"]
    assert context_scores(["", "the a"], gold) == (0.0, 0.0)


def test_empty_or_stopword_only_context_is_not_a_match():
    gold = ["The hub has two ethernet ports"]
    assert context_scores(["", "the a"], gold) == (0.0, 0.0)


def test_empty_or_stopword_only_context_is_not_a_match():
    gold = ["The hub has two ethernet ports"]
    assert context_scores(["", "the a"], gold) == (0.0, 0.0)


def test_empty_or_stopword_only_context_is_not_a_match():
    gold = ["The hub has two ethernet ports"]
    assert context_scores(["", "the a"], gold) == (0.0, 0.0)


def test_markdown_heading_parse_is_linear() -> None:
    start = time.perf_counter()
    parse_markdown(("# a" + " " * 1500 + "b\ntext\n").encode())
    assert time.perf_counter() - start < 0.5


def test_markdown_heading_edge_cases() -> None:
    doc = parse_markdown(b"## Title ##   \nbody\n#nospace\n")
    assert doc.segments[0].section == "Title"
    assert "#nospace" in doc.segments[0].text


def test_long_unbroken_word_is_split_into_bounded_chunks() -> None:
    pieces = chunk_segment(Segment("x" * 50_000), 50, 10)
    assert len(pieces) > 1
    assert max(len(p.text) for p in pieces) <= 50 * 102


def test_long_filename_keeps_extension() -> None:
    up = validate_upload("a" * 130 + ".pdf", b"%PDF-1.4", 1000)
    assert up.kind == "pdf"
    assert up.filename.endswith(".pdf")
    assert len(up.filename) <= 120


def test_terms_keep_non_ascii_words() -> None:
    assert terms("Привет мир") == ["привет", "мир"]
    assert terms("café") == ["café"]
    assert terms("北京") == ["北京"]


def test_chunk_overlap_must_be_below_chunk_tokens() -> None:
    with pytest.raises(ValidationError):
        Settings(chunk_tokens=20, chunk_overlap=30, _env_file=None)  # type: ignore[call-arg]
