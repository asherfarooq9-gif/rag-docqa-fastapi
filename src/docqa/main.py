"""ASGI entrypoint: `uvicorn docqa.main:app` or `python -m docqa`."""

import os
import sys

from fastapi import FastAPI

from docqa.api import create_app
from docqa.config import Settings


def _cli_host(argv: list[str]) -> str | None:
    """`uvicorn ... --host X` bypasses DOCQA_HOST; honour it so the exposure check is real."""
    for i, arg in enumerate(argv):
        if arg == "--host" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--host="):
            return arg.split("=", 1)[1]
    return None


def build_app(argv: list[str] | None = None) -> FastAPI:
    cfg = Settings()
    host = _cli_host(sys.argv if argv is None else argv) or os.environ.get("UVICORN_HOST")
    if host:
        cfg = cfg.model_copy(update={"host": host})
    return create_app(cfg)


app = build_app()
