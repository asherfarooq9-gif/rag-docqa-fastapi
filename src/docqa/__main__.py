"""`python -m docqa`: serve on DOCQA_HOST:DOCQA_PORT (the host the exposure check uses)."""

import uvicorn

from docqa.config import Settings


def run() -> None:
    cfg = Settings()
    cfg.check_exposure()
    uvicorn.run("docqa.main:app", host=cfg.host, port=cfg.port)


if __name__ == "__main__":
    run()
