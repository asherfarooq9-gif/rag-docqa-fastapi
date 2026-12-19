from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from docqa.api import create_app
from docqa.config import Settings
from docqa.service import DocQAService
from docqa.stores.sqlite_store import SQLiteStore

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def make_pdf(pages: list[str]) -> bytes:
    buf = BytesIO()
    c = canvas.Canvas(buf)
    for text in pages:
        y = 800
        for line in text.split("\n"):
            c.drawString(40, y, line)
            y -= 16
        c.showPage()
    c.save()
    return buf.getvalue()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        sqlite_path=str(tmp_path / "t.sqlite3"), chunk_tokens=50, chunk_overlap=10, _env_file=None
    )  # type: ignore[call-arg]


@pytest.fixture
def service(settings: Settings) -> Iterator[DocQAService]:
    svc = DocQAService(settings)
    yield svc
    svc.close()


@pytest.fixture
def loaded_service(service: DocQAService) -> DocQAService:
    for path in sorted(EXAMPLES.iterdir()):
        service.ingest(path.name, path.read_bytes())
    return service


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def mem_store() -> Iterator[SQLiteStore]:
    store = SQLiteStore(":memory:")
    yield store
    store.close()
