"""ASGI entrypoint: `uvicorn docqa.main:app`."""

from docqa.api import create_app

app = create_app()
