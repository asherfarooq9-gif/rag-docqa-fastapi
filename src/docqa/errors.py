"""Domain errors. Each carries the HTTP status the API layer maps it to,
so the service layer never imports FastAPI."""


class DocQAError(Exception):
    status_code = 500
    code = "internal_error"


class UploadTooLarge(DocQAError):
    status_code = 413
    code = "upload_too_large"


class CapacityExceeded(DocQAError):
    """Per-document chunk cap, store-wide chunk cap or per-request embedding budget."""

    status_code = 413
    code = "capacity_exceeded"


class Busy(DocQAError):
    status_code = 429
    code = "busy"


class UnsupportedFileType(DocQAError):
    status_code = 415
    code = "unsupported_file_type"


class UnprocessableDocument(DocQAError):
    status_code = 422
    code = "unprocessable_document"


class DuplicateDocument(DocQAError):
    status_code = 409
    code = "duplicate_document"


class DocumentNotFound(DocQAError):
    status_code = 404
    code = "document_not_found"


class ProviderError(DocQAError):
    """An external embedding/LLM provider failed (network, auth, quota)."""

    status_code = 502
    code = "provider_error"


class ConfigError(DocQAError):
    status_code = 500
    code = "config_error"


def embedder_version_message(stored: str | None, configured: str) -> str:
    was = f"version '{stored}'" if stored else "no version stamp (built before versioning)"
    return (
        f"The stored vectors were built with embedder {was}, but this build uses version "
        f"'{configured}'; the same text now embeds differently, so retrieval would silently "
        "degrade. Re-ingest: delete the store (or delete all documents) and upload them again."
    )
