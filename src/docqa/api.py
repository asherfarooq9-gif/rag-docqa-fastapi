"""FastAPI layer. Sync endpoints on purpose: parsing/embedding/SQLite are blocking, and
FastAPI runs `def` endpoints in a threadpool so they do not stall the event loop."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Path, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from docqa import __version__
from docqa.answering import QueryResult
from docqa.config import Settings
from docqa.errors import DocQAError, UploadTooLarge
from docqa.logging_config import configure_logging
from docqa.models import DocumentRecord
from docqa.security import ApiKeyMiddleware, BodyLimitMiddleware, TokenBucketLimiter
from docqa.service import DocQAService

log = logging.getLogger(__name__)
_MULTIPART_OVERHEAD = 64 * 1024


class DocumentOut(BaseModel):
    id: str
    filename: str
    content_type: str
    num_chunks: int
    num_pages: int | None
    created_at: str

    @classmethod
    def of(cls, d: DocumentRecord) -> "DocumentOut":
        return cls(**{f: getattr(d, f) for f in cls.model_fields})


class QueryIn(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


def create_app(settings: Settings | None = None, service: DocQAService | None = None) -> FastAPI:
    cfg = settings or Settings()
    cfg.check_exposure()  # refuse to start exposed and unauthenticated

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(cfg.log_level)
        if not cfg.auth_enforced:
            log.warning("API authentication is OFF (no DOCQA_API_KEY); loopback/explicit opt-out")
        app.state.service = service or DocQAService(cfg)
        yield
        app.state.service.close()

    # Interactive docs cannot send the X-API-Key header, so they only exist when auth is off.
    docs = (
        {} if not cfg.auth_enforced else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    )
    app = FastAPI(title="docqa", version=__version__, lifespan=lifespan, **docs)  # type: ignore[arg-type]
    limiter = (
        TokenBucketLimiter(cfg.rate_limit_per_minute, cfg.rate_limit_burst)
        if cfg.rate_limit_per_minute > 0
        else None
    )
    key = cfg.api_key.get_secret_value() if cfg.api_key else None
    # Added first = innermost: auth/rate limiting answer before any body byte is read.
    app.add_middleware(
        BodyLimitMiddleware,
        upload_path="/documents",
        upload_limit=cfg.max_upload_bytes + _MULTIPART_OVERHEAD,
        default_limit=cfg.max_json_body_bytes,
    )
    app.add_middleware(ApiKeyMiddleware, api_key=key, limiter=limiter)

    @app.exception_handler(DocQAError)
    async def handle_domain_error(_: Request, exc: DocQAError) -> JSONResponse:
        detail = str(exc)
        if exc.status_code >= 500:
            # Provider/config messages can echo upstream errors or settings: log, don't return.
            log.error("request failed", exc_info=exc)
            detail = "The server could not complete the request."
        return JSONResponse(
            status_code=exc.status_code, content={"error": exc.code, "detail": detail}
        )

    def svc(request: Request) -> DocQAService:
        service_: DocQAService = request.app.state.service
        return service_

    @app.get("/health")
    def health() -> dict[str, str]:
        """Public liveness probe (container healthcheck). Reveals nothing about the setup."""
        return {"status": "ok"}

    @app.get("/health/details")
    def health_details(request: Request) -> dict[str, object]:
        s = svc(request)
        return {
            "status": "ok",
            "version": __version__,
            "embedder": s.embedder.name,
            "llm": s.llm.name,
            "documents": len(s.list_documents()),
        }

    @app.post("/documents", status_code=201)
    def upload_document(request: Request, file: Annotated[UploadFile, File()]) -> DocumentOut:
        limit = cfg.max_upload_bytes
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > limit + _MULTIPART_OVERHEAD:
            raise UploadTooLarge(f"Request body exceeds the {limit} byte limit.")
        data = file.file.read(limit + 1)  # +1 so validate_upload can detect overflow
        return DocumentOut.of(svc(request).ingest(file.filename, data))

    @app.get("/documents")
    def list_documents(request: Request) -> list[DocumentOut]:
        return [DocumentOut.of(d) for d in svc(request).list_documents()]

    @app.delete("/documents/{doc_id}", status_code=204)
    def delete_document(
        request: Request, doc_id: Annotated[str, Path(pattern=r"^[0-9a-f]{12}$")]
    ) -> Response:
        svc(request).delete(doc_id)
        return Response(status_code=204)

    @app.post("/query")
    def query(request: Request, body: QueryIn) -> QueryResult:
        return svc(request).query(body.question, body.top_k)

    return app
