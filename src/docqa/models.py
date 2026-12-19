"""Plain data types shared by parsing, storage, retrieval and answering."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    """A parsed span of text with the location metadata we want to cite."""

    text: str
    page: int | None = None
    section: str | None = None


@dataclass(frozen=True)
class ChunkRecord:
    id: str  # "<doc_id>:<ordinal>" - stable, human-readable citation key
    doc_id: str
    ordinal: int
    text: str
    page: int | None
    section: str | None
    filename: str = ""


@dataclass(frozen=True)
class DocumentRecord:
    id: str
    filename: str
    content_type: str
    sha256: str
    num_chunks: int
    num_pages: int | None
    created_at: str


@dataclass(frozen=True)
class ScoredChunk:
    chunk: ChunkRecord
    score: float
    vector_score: float | None = None
    bm25_score: float | None = None
