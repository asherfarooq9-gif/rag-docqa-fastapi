from fastapi.testclient import TestClient

from docqa.config import Settings
from tests.conftest import EXAMPLES, make_pdf


def _upload(client: TestClient, name: str, data: bytes, ctype: str = "text/plain"):  # type: ignore[no-untyped-def]
    return client.post("/documents", files={"file": (name, data, ctype)})


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    body = client.get("/health/details").json()
    assert body["embedder"].startswith("hashing")
    assert body["llm"] == "extractive-fake"


def test_full_lifecycle(client: TestClient) -> None:
    path = EXAMPLES / "beekeeping_basics.txt"
    r = _upload(client, path.name, path.read_bytes())
    assert r.status_code == 201
    doc = r.json()
    assert client.get("/documents").json()[0]["id"] == doc["id"]

    q = client.post("/query", json={"question": "Why does a beekeeper use smoke?"}).json()
    assert q["answerable"] is True
    assert q["citations"][0]["filename"] == "beekeeping_basics.txt"

    assert client.delete(f"/documents/{doc['id']}").status_code == 204
    assert client.delete(f"/documents/{doc['id']}").status_code == 404
    assert client.get("/documents").json() == []


def test_pdf_upload(client: TestClient) -> None:
    r = _upload(client, "m.pdf", make_pdf(["Page one.", "Valve torque is 45 newton metres."]),
                "application/pdf")  # fmt: skip
    assert r.status_code == 201
    assert r.json()["num_pages"] == 2


def test_bad_inputs_map_to_http_codes(client: TestClient) -> None:
    assert _upload(client, "x.exe", b"MZ").status_code == 415
    assert _upload(client, "x.pdf", b"nope").status_code == 415
    assert _upload(client, "x.txt", b"").status_code == 422
    _upload(client, "a.txt", b"Same content here.")
    assert _upload(client, "b.txt", b"Same content here.").status_code == 409
    assert client.delete("/documents/not-an-id").status_code == 422
    assert client.post("/query", json={"question": "x"}).status_code == 422
    assert client.post("/query", json={"question": "valid?", "top_k": 99}).status_code == 422


def test_oversize_upload_is_413(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from docqa.api import create_app

    s = Settings(sqlite_path=str(tmp_path / "s.db"), max_upload_bytes=100, _env_file=None)  # type: ignore[call-arg]
    with TestClient(create_app(s)) as c:
        assert _upload(c, "big.txt", b"a" * 101).status_code == 413
        assert _upload(c, "big2.txt", b"a" * (200_000)).status_code == 413


def test_error_body_shape(client: TestClient) -> None:
    body = _upload(client, "x.exe", b"MZ").json()
    assert body["error"] == "unsupported_file_type"
    assert "detail" in body


def test_traversal_filename_is_sanitised(client: TestClient) -> None:
    r = _upload(client, "../../etc/evil.txt", b"harmless text about rivers")
    assert r.status_code == 201
    assert r.json()["filename"] == "evil.txt"


def test_provider_errors_do_not_leak_details(settings: Settings) -> None:
    from docqa.api import create_app
    from docqa.errors import ProviderError
    from docqa.service import DocQAService

    svc = DocQAService(settings)

    def boom(*_: object, **__: object) -> None:
        raise ProviderError("401 Incorrect API key provided: sk-secret-1234")

    svc.query = boom  # type: ignore[method-assign,assignment]
    with TestClient(create_app(settings, service=svc)) as c:
        r = c.post("/query", json={"question": "anything here?"})
    assert r.status_code == 502
    assert "sk-secret" not in r.text
