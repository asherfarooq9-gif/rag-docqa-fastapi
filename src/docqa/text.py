"""Tokenisation helpers.

Two deliberately different notions of "token":
* `count_tokens` approximates LLM tokens (words + punctuation) for chunk sizing.
  A real BPE tokenizer (tiktoken) downloads its vocabulary at runtime, which
  breaks offline use, so we use a stable approximation instead.
* `terms` is the lexical view (lowercase, stopword-free, crudely stemmed) used
  by BM25, the hashing embedder and the confidence gate.
"""

import re

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_WORD_RE = re.compile(r"[^\W_]+")  # any Unicode letter/digit run
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_STOPWORD_TEXT = (
    "a an and are as at be been but by can did do does for from had has have how i in is it its "
    "of on or that the their there these they this to was were what when where which who whom "
    "why will with would about into than then so such not no if"
)
STOPWORDS = frozenset(_STOPWORD_TEXT.split())


def count_tokens(text: str) -> int:
    return len(_TOKEN_RE.findall(text))


def stem(word: str) -> str:
    """Very light suffix stripping so 'rivers' matches 'river'. Not a real stemmer."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def terms(text: str) -> list[str]:
    return [stem(w) for w in _WORD_RE.findall(text.casefold()) if w not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    flat = " ".join(text.split())
    return [s for s in _SENTENCE_SPLIT_RE.split(flat) if s]
