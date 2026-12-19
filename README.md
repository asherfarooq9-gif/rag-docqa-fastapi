# docqa — document Q&A (RAG) service with citations and an "I don't know" path

Upload PDF / TXT / Markdown files, then ask questions. Answers carry **citations** (chunk id, filename, page or section) and the service **refuses to answer** when retrieval finds no support, instead of guessing.

It runs fully offline by default (deterministic fake embedder + extractive fake LLM) so you can clone, test and demo with no API keys. Real OpenAI / Anthropic providers are implemented but **untested here** (see [Limitations](#limitations)).

## Architecture

```mermaid
flowchart LR
  U[Client] -->|POST /documents| API[FastAPI]
  API --> V[validate: ext, size, magic bytes, safe name]
  V --> P[parse: PDF pages / Markdown headings / TXT]
  P --> C[chunk: sentence-aware, token budget, overlap]
  C --> E[Embedder interface]
  E --> S[(VectorStore interface)]
  S --- S1[SQLite + numpy - default]
  S --- S2[Postgres + pgvector]
  U -->|POST /query| API
  API --> H[Hybrid retrieval]
  H --> B[BM25 in-process] & S
  B & S --> F[Reciprocal Rank Fusion] --> R[Reranker interface]
  R --> G{support score >= threshold?}
  G -- no --> IDK["I don't know"]
  G -- yes --> L[LLM interface: delimited, escaped prompt]
  L --> X[verify cited chunk ids]
  X -->|none valid| IDK
  X --> A[answer + citations]
```

## Quickstart

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e . --no-deps
python scripts/demo.py                       # offline demo on examples/
python -m docqa                              # API on 127.0.0.1:8000, docs at /docs (auth off)

curl -F "file=@examples/beekeeping_basics.txt" localhost:8000/documents
curl localhost:8000/query -H 'content-type: application/json' \
     -d '{"question": "How much honey do bees need to survive the winter?"}'
```

Docker (verified: image builds, runs as non-root uid 10001, `/health` returns ok, container reports healthy):
`docker compose up app` (needs `DOCQA_API_KEY` in `.env`: the image binds 0.0.0.0, so it refuses to start without a key; ports are published on 127.0.0.1 only, set `DOCQA_BIND=0.0.0.0` to expose). pgvector variant: set `POSTGRES_PASSWORD` in `.env`, then `docker compose --profile pgvector up`. **UNVERIFIED:** no Docker daemon in the hardening environment, so only `docker compose config` rendering was checked after these changes, not the running containers.

## API

| Method & path | Purpose | Notable statuses |
|---|---|---|
| `POST /documents` (multipart `file`) | Ingest a PDF/TXT/MD | 201; 409 duplicate (same SHA-256); 413 too large; 415 bad type/content; 422 unreadable/empty/encrypted |
| `GET /documents` | List documents | 200 |
| `DELETE /documents/{id}` | Remove doc + its chunks | 204; 404; 422 malformed id |
| `POST /query` `{"question", "top_k"?}` | Answer with citations | 200 (check `answerable`); 422 invalid body; 502 provider failure |
| `GET /health` | Public liveness probe, `{"status":"ok"}` only | 200 |
| `GET /health/details` | Version, embedder, LLM, document count (needs key) | 200; 401 |

All routes except `/health` require `X-API-Key` when `DOCQA_API_KEY` is set (401 otherwise; 429 + `Retry-After` when rate-limited).

Example answer (real output, offline providers):

```json
{"answerable": true,
 "answer": "Bees need about twenty kilograms of honey to survive the winter, so the beekeeper must leave enough behind. [f7a20dc9bc06:3]",
 "confidence": 0.833, "reason": null,
 "citations": [{"chunk_id": "f7a20dc9bc06:3", "filename": "beekeeping_basics.txt", "page": null, "section": null, "...": "..."}]}
```
Refusal: `{"answerable": false, "answer": "I don't know based on the uploaded documents.", "reason": "low_retrieval_confidence", "citations": []}`.

## Configuration (env, prefix `DOCQA_`; see `.env.example`)

| Variable | Default | Meaning |
|---|---|---|
| `EMBEDDING_PROVIDER` | `hashing` | `hashing` (offline, lexical) or `openai` |
| `LLM_PROVIDER` | `extractive` | `extractive` (offline), `anthropic`, `openai` |
| `STORE` | `sqlite` | `sqlite` or `pgvector` (needs `DATABASE_URL`; no default credentials) |
| `POSTGRES_PASSWORD` | – | Compose only: required by the `pgvector` profile (URL-safe chars) |
| `SQLITE_PATH` | `data/docqa.sqlite3` | SQLite file |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | – | Standard vendor variable names |
| `ANTHROPIC_MODEL` / `OPENAI_MODEL` | `claude-sonnet-5-5` / `gpt-4o-mini` | Model ids (check they exist for your account) |
| `OPENAI_EMBEDDING_MODEL` / `_DIM` | `text-embedding-3-small` / `1536` | Dim must match the model |
| `MAX_PDF_CHARS` | 2000000 | Cap on extracted PDF text (decompression-bomb guard) |
| `PDF_MAX_CONCURRENCY` | 4 | Simultaneous PDF worker processes; extra uploads wait 5 s then get 429 `busy` |
| `PDF_TIMEOUT_S`, `PDF_MEMORY_MB` | 30, 1024 | PDF text extraction runs in a child process killed after this wall-clock time and limited to this much address space (POSIX) |
| `MAX_UPLOAD_BYTES`, `MAX_PDF_PAGES` | 10 MiB, 300 | Upload limits (counted as bytes stream in, so chunked requests cannot bypass them) |
| `MAX_CHUNKS_PER_DOC`, `MAX_TOTAL_CHUNKS` | 2000, 50000 | Chunk caps per document / whole store (413 `capacity_exceeded`) |
| `MAX_EMBED_CHARS_PER_REQUEST` | 2000000 | Max characters sent to the embedder per upload; checked before any embedding call |
| `MAX_JSON_BODY_BYTES` | 65536 | Body cap for every non-upload route |
| `CHUNK_TOKENS`, `CHUNK_OVERLAP` | 180, 30 | Chunk size/overlap (approximate tokens) |
| `TOP_K`, `CANDIDATE_K` | 4, 20 | Final passages / per-retriever candidates |
| `MIN_CONFIDENCE` | 0.3 | Support-score threshold below which we say "I don't know" |
| `API_KEY` | unset | Shared secret for the `X-API-Key` header (min 16 chars). Setting it also disables `/docs` |
| `AUTH_DISABLED` | `false` | Explicit opt-out; required to serve on a non-loopback host without a key |
| `HOST`, `PORT` | `127.0.0.1`, 8000 | Bind address for `python -m docqa` (the image and compose pin `0.0.0.0`) |
| `RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_BURST` | 120, 30 | In-memory token bucket per API key (valid key) or peer IP; `0` per minute disables |

**Secure by default:** if `HOST` (or `uvicorn --host`) is not loopback and no `API_KEY` is set, the app refuses to start with a clear message unless `AUTH_DISABLED=true`. On loopback with no key it serves unauthenticated and logs a warning. The check sees `DOCQA_HOST`, `uvicorn --host` and `UVICORN_HOST`; other launchers (gunicorn `-b`, `--uds`, `--fd`) are **not** detected, so set `DOCQA_API_KEY` there. Unstamped legacy stores built with an OpenAI embedder are accepted (their vectors never depended on the tokeniser). The limiter is per process and in memory; behind a reverse proxy all unauthenticated clients share the proxy IP.

Switching embedder on an existing store is refused at startup (vectors from different models are not comparable). Each store also records an `embedder_version`, bumped whenever the same text would embed differently (e.g. the Unicode tokeniser change). A store built by another version — or an unstamped store that already holds documents — is refused with a re-ingest message instead of silently returning poor matches. **Upgrading from a pre-hardening store with documents requires re-ingesting.**

## Supply-chain pinning

GitHub Actions are pinned to full commit SHAs (tag in a trailing comment), and the `python:3.12-slim` and `pgvector/pgvector:pg16` images to their multi-arch index digests (fetched from the Docker Hub registry API on 2026-12-19). Python dependencies in `requirements.txt` are pinned by version, not by hash. Refresh pins deliberately; a test fails on unpinned references. **UNVERIFIED:** the pinned workflow has not been run on GitHub and the pinned images have not been pulled/built (no Docker daemon here).

## Development

```bash
ruff check . && ruff format --check . && mypy        # lint + strict types on src
pytest --cov=docqa                                   # tests
bandit -r src && pip-audit -r requirements.txt       # security
# pgvector integration test (needs a DISPOSABLE Postgres with the vector extension):
DOCQA_TEST_DATABASE_URL=postgresql://<user>:<password>@localhost:5432/<db> pytest tests/test_pgvector_store.py
```

## Measured results (offline providers, this repo's tests, one run)

* Tests (after hardening, one run): **132 pass with a local Postgres 16 + pgvector** (the pgvector tests, including connection-loss reconnect, run for real); 127 pass + 5 skipped without Postgres. Coverage 93% with Postgres, 88% without (`pdf_worker.py` runs in a child process so the line coverage tool does not see it; `llm.py` real-provider paths are partly unexecuted; `main.py` and `__main__.py` are entrypoints).
* Ruff, ruff format, mypy (strict), bandit: clean. `pip-audit -r requirements.txt`: no known vulnerabilities (at time of run).
* **Retrieval recall** on `examples/` (3 docs → 16 chunks at 50-token chunks; 10 hand-written questions; hit = a retrieved chunk contains the gold sentence fragment):

  | | k=1 | k=3 |
  |---|---|---|
  | BM25 only | 1.00 | 1.00 |
  | Vector only (hashing) | 0.80 | 0.90 |
  | Hybrid (RRF + overlap rerank) — what ships | 0.90 | 1.00 |

  **Caveat:** 16 chunks and questions I wrote while looking at the corpus. This is a regression guard, not a benchmark; it cannot show how the system behaves on real data, and it does *not* show hybrid beating BM25 (here BM25 alone was better at k=1). The hashing embedder is purely lexical, so "vector" and "BM25" are two views of word overlap, not keyword vs semantic. Only the hybrid row is asserted in tests; the other two rows were a one-off ablation script.
* Refusal check: 3 off-topic questions are all refused; 10/10 answerable questions were answered. The threshold (0.3) was chosen after looking at these same questions, so that number is optimistic.
* Postgres 16 + pgvector (apt, local): the pgvector integration test passes and `scripts/demo.py` gives the same answers with `DOCQA_STORE=pgvector`. Not run: the docker-compose pgvector profile and the CI workflow.
* No latency or throughput benchmarks were run; none are claimed.

## Limitations

* **Hashing embedder is lexical** — no synonyms or semantics; far weaker than a real embedding model. It exists for offline tests/demos.
* **Real providers are untested here** (no network to OpenAI/Anthropic in the build sandbox): `OpenAIEmbedder`, `OpenAILLM`, `AnthropicLLM` are covered only by stub-client unit tests of request shape. They need your API key and a first real run.
* **Confidence gate is lexical** (fraction of question terms present in the best chunk). It refuses well-paraphrased questions that share few words with the text, and it **can be fooled by partly on-topic nonsense** (e.g. "capital of beekeeping" scores 0.5 and passes). Not calibrated; tuned on a tiny set.
* Prompt-injection defences (escaping, delimiters, system rules, citation verification) reduce risk, **do not eliminate it**, and were not tested against a live LLM. The extractive fake can quote injected text verbatim (it never obeys it).
* Brute-force vector search and an in-process BM25 index: fine to ~10^5 chunks, rebuilt per process after each change; no ANN index, no incremental BM25. BM25Okapi gives zero weight to a term present in half of a 2-chunk corpus (idf=0) — irrelevant at real sizes, visible in toy tests.
* Token counts are an approximation (word/punctuation count), not a model tokenizer.
* PDFs: text layer only (no OCR, no table/column handling); encrypted PDFs rejected. Single shared API key (no users, no multi-tenant isolation); rate limiting is per process.
* English-centric stopwords/stemmer.

## What I would do next

Evaluate with real embeddings + a real LLM on a public QA set (a few hundred questions) with a faithfulness check; a cross-encoder reranker; calibrated confidence (score distributions or an NLI check on the answer); auth + per-user collections; background ingestion; OCR; HNSW index for pgvector.
