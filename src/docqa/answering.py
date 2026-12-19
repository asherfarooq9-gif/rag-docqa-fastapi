"""Query-time orchestration: retrieve -> confidence gate -> generate -> verify citations."""

import logging
import re

from pydantic import BaseModel

from docqa.llm import LLM
from docqa.models import ScoredChunk
from docqa.prompting import IDK_TEXT
from docqa.retrieval import HybridRetriever
from docqa.text import terms

log = logging.getLogger(__name__)
_CITE_RE = re.compile(r"\[([0-9a-f]{12}:\d+)\]")


class Citation(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page: int | None
    section: str | None
    snippet: str
    retrieval_score: float


class QueryResult(BaseModel):
    answerable: bool
    answer: str
    confidence: float
    reason: str | None = None
    citations: list[Citation]


def support_score(question: str, passages: list[ScoredChunk]) -> float:
    """Fraction of the question's content terms found in the single best chunk.

    Deliberately lexical and embedder-independent: cosine scales differ between
    models, whereas "does any passage even mention what was asked" is stable.
    Weakness: a purely paraphrased question can score low (see README).
    """
    q = set(terms(question))
    if not q or not passages:
        return 0.0
    return max(len(q & set(terms(p.chunk.text))) / len(q) for p in passages)


def _citation(p: ScoredChunk) -> Citation:
    c = p.chunk
    snippet = c.text if len(c.text) <= 240 else c.text[:237] + "..."
    return Citation(
        chunk_id=c.id, document_id=c.doc_id, filename=c.filename, page=c.page,
        section=c.section, snippet=snippet, retrieval_score=round(p.score, 5),
    )  # fmt: skip


class AnswerService:
    def __init__(self, retriever: HybridRetriever, llm: LLM, min_confidence: float) -> None:
        self._retriever = retriever
        self._llm = llm
        self._min_confidence = min_confidence

    def _idk(self, confidence: float, reason: str) -> QueryResult:
        return QueryResult(
            answerable=False, answer=IDK_TEXT, confidence=confidence, reason=reason, citations=[]
        )

    def query(self, question: str, top_k: int) -> QueryResult:
        passages = self._retriever.retrieve(question, top_k)
        confidence = round(support_score(question, passages), 3)
        if not passages:
            return self._idk(0.0, "no_documents_matched")
        if confidence < self._min_confidence:
            log.info("low confidence", extra={"ctx": {"confidence": confidence}})
            return self._idk(confidence, "low_retrieval_confidence")

        raw = self._llm.answer(question, passages)
        by_id = {p.chunk.id: p for p in passages}
        cited = list(dict.fromkeys(cid for cid in _CITE_RE.findall(raw) if cid in by_id))
        if not raw:
            return self._idk(confidence, "empty_answer")
        if raw.rstrip(".").strip().lower() == "i don't know":
            return self._idk(confidence, "model_declined")
        if not cited:
            # An answer with no verifiable citation is treated as unsupported.
            return self._idk(confidence, "no_valid_citations")
        # Drop markers the model invented so the text never shows a source we cannot back.
        answer = _CITE_RE.sub(lambda m: m.group(0) if m.group(1) in by_id else "", raw)
        answer = re.sub(r"[ \t]{2,}", " ", answer).strip()
        return QueryResult(
            answerable=True, answer=answer, confidence=confidence,
            citations=[_citation(by_id[cid]) for cid in cited],
        )  # fmt: skip
