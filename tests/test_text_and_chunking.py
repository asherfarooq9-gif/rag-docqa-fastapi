import itertools

import pytest

from docqa.chunking import chunk_segment, chunk_segments
from docqa.models import Segment
from docqa.text import count_tokens, split_sentences, stem, terms


def test_terms_drop_stopwords_and_stem() -> None:
    assert terms("The rivers were flowing") == ["river", "flow"]


def test_stem_handles_ies_plural() -> None:
    assert stem("nurseries") == stem("nursery") == "nursery"


def test_stem_keeps_short_words() -> None:
    assert stem("is") == "is"
    assert stem("bus") == "bus"


def test_split_sentences() -> None:
    assert split_sentences("One. Two!  Three?") == ["One.", "Two!", "Three?"]


def test_chunks_respect_token_budget_and_metadata() -> None:
    text = " ".join(f"Sentence number {i} has a few words." for i in range(60))
    pieces = chunk_segment(Segment(text, page=3, section="A > B"), max_tokens=40, overlap=10)
    assert len(pieces) > 3
    assert all(count_tokens(p.text) <= 40 for p in pieces)
    assert all(p.page == 3 and p.section == "A > B" for p in pieces)


def test_overlap_repeats_trailing_sentence() -> None:
    text = "Alpha one two. Beta three four. Gamma five six. Delta seven eight."
    pieces = chunk_segment(Segment(text), max_tokens=12, overlap=5)
    assert len(pieces) >= 2
    for a, b in itertools.pairwise(pieces):
        last_sentence = split_sentences(a.text)[-1]
        assert last_sentence in b.text


def test_no_chunk_is_only_overlap() -> None:
    pieces = chunk_segment(Segment("Short one. Short two."), max_tokens=100, overlap=10)
    assert len(pieces) == 1


def test_overlong_sentence_is_hard_split() -> None:
    sentence = " ".join(["word"] * 200) + "."
    pieces = chunk_segment(Segment(sentence), max_tokens=50, overlap=5)
    assert len(pieces) >= 4
    assert all(count_tokens(p.text) <= 50 for p in pieces)


def test_overlap_must_be_smaller_than_budget() -> None:
    with pytest.raises(ValueError):
        chunk_segment(Segment("x."), max_tokens=10, overlap=10)


def test_chunks_never_span_segments() -> None:
    segs = [Segment("Page one text.", page=1), Segment("Page two text.", page=2)]
    pieces = chunk_segments(segs, 100, 10)
    assert [p.page for p in pieces] == [1, 2]
