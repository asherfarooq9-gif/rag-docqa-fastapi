"""Integration test for the pgvector store.

Use a DISPOSABLE database: the test drops docqa tables before and after.
Skipped unless DOCQA_TEST_DATABASE_URL points at a Postgres with pgvector available, e.g.
    docker compose up -d db
    DOCQA_TEST_DATABASE_URL=postgresql://docqa:docqa@localhost:5432/docqa \
        pytest tests/test_pgvector_store.py
"""

import os
import uuid

import pytest

from docqa.embeddings import HashingEmbedder
from tests.test_store import add

URL = os.environ.get("DOCQA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="DOCQA_TEST_DATABASE_URL not set")


def _reset() -> None:
    import psycopg

    assert URL
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, documents, meta CASCADE")


def test_pgvector_roundtrip() -> None:
    from docqa.stores.pgvector_store import PgVectorStore

    assert URL
    _reset()
    emb = HashingEmbedder(64)
    store = PgVectorStore(URL, emb.dim)
    doc_id = uuid.uuid4().hex[:12]
    try:
        store.check_embedder(emb.name, emb.dim)
        r0 = store.revision()
        add(store, emb, doc_id, ["Honey bees build wax comb.", "Mangroves anchor river mud."])
        assert store.revision() == r0 + 1
        hits = store.vector_search(emb.embed(["wax comb bees"])[0], 2)
        assert hits[0][0].text.startswith("Honey bees")
        assert any(c.id.startswith(doc_id) for c in store.all_chunks())
    finally:
        store.delete_document(doc_id)
        store.close()
        _reset()
