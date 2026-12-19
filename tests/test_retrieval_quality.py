"""Minimal retrieval-quality check on the sample corpus.

CAVEAT: 3 tiny documents (~25 chunks) and 10 questions I wrote myself with the corpus
in view. Recall@k on a corpus this small is easy and says little about real-world
quality; treat it as a regression guard, not a benchmark.
"""

import pytest

from docqa.service import DocQAService

# (question, substring that must appear in a retrieved chunk)
GOLD = [
    ("How often was the clockwork motor wound?", "wound by hand every four hours"),
    ("What did the keeper do when fog hid the beam?", "sounded a horn"),
    ("How often were coal and lamp oil delivered?", "only once a month"),
    ("How do sailors identify a lighthouse?", "pattern of flashes"),
    ("How many eggs can the queen lay per day?", "two thousand eggs"),
    ("Why does a beekeeper use smoke?", "calms the bees"),
    ("How much honey do bees need to survive the winter?", "twenty kilograms"),
    ("What is the most serious pest of honey bees?", "Varroa mites"),
    ("Why do dams harm a delta?", "Dams upstream trap silt"),
    ("Which animals use the delta as a nursery?", "nurseries for many sea fish"),
]
UNANSWERABLE = [
    "What is the capital of Mars?",
    "Who won the 1998 football world cup?",
    "How do I configure a PostgreSQL replica?",
]


def recall_at_k(svc: DocQAService, k: int) -> float:
    hits = 0
    for question, gold in GOLD:
        retriever = svc._answers._retriever
        top = retriever.retrieve(question, k)
        hits += any(gold in s.chunk.text for s in top)
    return hits / len(GOLD)


def test_recall_at_k(loaded_service: DocQAService, capsys: pytest.CaptureFixture[str]) -> None:
    r1, r3, r5 = (recall_at_k(loaded_service, k) for k in (1, 3, 5))
    with capsys.disabled():
        print(f"\nrecall@1={r1:.2f} recall@3={r3:.2f} recall@5={r5:.2f} (n={len(GOLD)})")
    assert r3 >= 0.9


def test_unanswerable_are_refused(loaded_service: DocQAService) -> None:
    refused = [not loaded_service.query(q).answerable for q in UNANSWERABLE]
    assert all(refused)


def test_answerable_are_not_refused(loaded_service: DocQAService) -> None:
    answered = [loaded_service.query(q).answerable for q, _ in GOLD]
    assert sum(answered) >= 9
