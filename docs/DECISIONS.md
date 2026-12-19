# Design decisions (and the trade-offs behind them)

1. **Interfaces for embedder, LLM, store, reranker.** Real providers need network and keys; tests and demos must not. Each seam is a small `Protocol` with an offline fake default. Cost: a little indirection. Win: the whole pipeline is testable and swappable.

2. **Hashing embedder as the offline default.** Deterministic (blake2b, not Python's per-process salted `hash`), no model download. It is *lexical*; it will never match "car" to "automobile". I say so in the README rather than pretend it is semantic. A real model is one env var away.

3. **Hybrid search with Reciprocal Rank Fusion.** BM25 catches exact terms/IDs; vectors catch loose matches. Their scores are on different scales, so I fuse **ranks** (`1/(60+rank)`) — nothing to tune. Honest result: on my tiny corpus BM25 alone did as well or better; hybrid's value shows with real embeddings and messier queries, which I have not measured.

4. **SQLite + numpy default store, pgvector option.** Exact brute-force cosine is simple, correct and fast enough for tens of thousands of chunks, with no server. pgvector gives persistence/concurrency/scale. Same `VectorStore` protocol; the pgvector store was tested against a real local Postgres 16 + pgvector, not in CI here.

5. **BM25 in process memory, rebuilt when a `revision` counter changes.** Simple and correct for one process. Trade-off: each process rebuilds after changes and memory grows with the corpus. Postgres full-text search would remove this at the cost of a different ranking function.

6. **Sentence-aware chunking per page/section.** Chunks never straddle a page, so the cited page is exact; never cut mid-sentence; overlap protects answers at boundaries. "Tokens" are approximated by word/punctuation counts because tiktoken downloads its vocabulary (breaks offline use).

7. **Refuse instead of guess.** Two gates: (a) a lexical support score before calling the LLM (cheap, embedder-independent); (b) after generation, every cited `[chunk_id]` must be one we actually retrieved, else the answer is discarded. Trade-off: the lexical gate refuses some good paraphrased questions and passes some partly-on-topic nonsense.

8. **Prompt-injection posture: contain, don't trust.** Documents are escaped and placed inside `<document>` tags in the user turn; the system prompt says they are data. This lowers risk but is no guarantee. Citation verification and "answer only from documents" limit the damage, and the service has no tools/actions an injected prompt could abuse.

9. **Upload hardening.** Extension allow-list, byte limit, magic-byte check for PDFs, UTF-8/no-NUL check for text, page limit, encrypted PDFs rejected. The client's filename is only *sanitised metadata*; files are never written to disk under that name, so path traversal cannot happen.

10. **Sync endpoints.** Parsing, embedding and SQLite are blocking; plain `def` endpoints run in FastAPI's threadpool — simpler and safer than `async def` plus manual thread offloading.

11. **Embedder identity pinned in the store.** Mixing vectors from two models silently destroys retrieval, so the store records `name|dim` and refuses a mismatch at startup.

12. **SDK drift.** The installed Anthropic SDK's `messages.create` does not accept `temperature` for current models (mypy caught it), so it is omitted; the OpenAI path uses `max_completion_tokens`. This is why real-provider code is type-checked even though it can't be run here.
