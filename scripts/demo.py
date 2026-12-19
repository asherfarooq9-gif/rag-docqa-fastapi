"""Ingest the sample corpus and ask a few questions, fully offline.

    python scripts/demo.py

Uses a throwaway SQLite file and the offline hashing embedder + extractive LLM unless
DOCQA_* env vars say otherwise. Set DOCQA_STORE=pgvector to run against Postgres.
"""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from docqa.config import Settings  # noqa: E402
from docqa.service import DocQAService  # noqa: E402

QUESTIONS = [
    "How often was the clockwork motor wound?",
    "Why does a beekeeper use smoke?",
    "Why do dams harm a delta?",
    "What is the capital of Mars?",
]


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            sqlite_path=str(Path(tmp) / "demo.sqlite3"),
            chunk_tokens=50,  # small so the tiny sample docs split into several chunks
            chunk_overlap=10,
        )
        svc = DocQAService(settings)
        for path in sorted((ROOT / "examples").iterdir()):
            doc = svc.ingest(path.name, path.read_bytes())
            print(f"ingested {doc.filename}: {doc.num_chunks} chunks")
        for question in QUESTIONS:
            res = svc.query(question)
            print(f"\nQ: {question}\nA: {res.answer}")
            print(f"   answerable={res.answerable} confidence={res.confidence} reason={res.reason}")
            for c in res.citations:
                where = f"page {c.page}" if c.page else (c.section or "-")
                print(f"   cite [{c.chunk_id}] {c.filename} ({where})")
        svc.close()


if __name__ == "__main__":
    main()
