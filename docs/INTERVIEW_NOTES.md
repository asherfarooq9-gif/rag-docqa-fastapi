# Interview notes

## 10 likely questions

1. **Walk me through an upload.** Validate (extension, size, magic bytes, UTF-8) → parse (PDF per page, Markdown per heading path, TXT) → chunk sentence-aware with a token budget and overlap, per page/section → embed → store chunks + vectors in one transaction → bump a revision counter. Duplicate files are caught by SHA-256 (409).
2. **Why hybrid search?** BM25 is great for exact terms, names and codes; dense vectors help when wording differs. Fusing them usually beats either alone. In *my* tiny test BM25 alone scored as well or better (k=1: 1.00 vs 0.90 hybrid) and my embedder is lexical, so I can't claim a semantic benefit from this repo.
3. **What is RRF and why not a weighted score sum?** Score = Σ 1/(60+rank) across retrievers. BM25 and cosine scores aren't comparable and shift with the corpus; ranks are. No calibration needed.
4. **How do you stop hallucinated answers?** (a) Refuse if no retrieved chunk covers enough of the question's terms; (b) answers must cite `[chunk_id]`s and any id not in the retrieved set is dropped; no valid citation → "I don't know". That reduces but doesn't eliminate hallucination — a model can still misread a real chunk.
5. **How do you handle prompt injection in documents?** Escape document text, wrap it in `<document>` tags, system prompt says documents are untrusted data, answers are citation-checked, no tools to abuse. I tested the escaping (a doc trying to close its tag), not a live model's resistance — untested.
6. **Why is the default embedder fake? Is it any good?** Deterministic feature hashing of stems/bigrams: lexical only. It makes tests reproducible offline. For real use set `DOCQA_EMBEDDING_PROVIDER=openai`; I have not run that path.
7. **How would this scale?** Brute-force numpy search is O(N·d) — fine to ~10^5 chunks. Beyond that: pgvector with HNSW, BM25 in Postgres FTS/OpenSearch, background ingestion, several workers (the BM25 cache already keys off a DB revision).
8. **How do you chunk and why overlap?** Sentences are packed up to ~180 approximate tokens; the last ≤30 tokens of sentences repeat in the next chunk so a fact straddling a boundary appears whole in at least one chunk. Chunks never cross pages, so citations are exact.
9. **How did you evaluate retrieval?** Recall@k on 10 hand-written questions over a 16-chunk corpus: hybrid 0.90@1, 1.00@3. That's a regression test, not evidence of quality: tiny corpus, questions written by me with the text in view. Real evaluation needs a larger labelled set and an answer-faithfulness metric.
10. **What security work did you do?** Upload allow-list/limits/magic bytes, sanitised filenames (never used as a path), parameterised SQL, secrets only via env (`SecretStr`), non-root Docker, bandit + pip-audit clean at time of run, domain errors that don't leak internals. Not done: auth, rate limiting, malware scanning, proxy-level body limits.

## 5 things to understand before putting this on your CV

1. **Which parts are real vs fake.** Offline mode = lexical hashing embedder + extractive "LLM". The OpenAI/Anthropic code paths have **never been run end-to-end**; run them with your own keys before claiming a "GPT/Claude-powered" system.
2. **The numbers.** Recall 0.90/1.00 comes from 16 chunks and 10 self-written questions. Say "small regression test", never "high accuracy".
3. **How BM25, vector search and RRF work.** Be able to compute an RRF score by hand and explain why BM25 gave 0 for a term in half of a 2-chunk corpus (idf = 0).
4. **The confidence gate's weakness.** It's lexical: refuses paraphrases, can pass partly on-topic nonsense. Know the better options (calibrated retrieval scores, NLI/faithfulness check, LLM judge).
5. **Prompt injection is mitigated, not solved.** Explain what escaping and delimiters do and don't protect against, and why having no tool access limits the damage.
