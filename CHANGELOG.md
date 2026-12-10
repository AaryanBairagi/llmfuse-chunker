# Changelog

All notable changes to llmfuse-chunker are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-10

### Added

- `LLMFuseChunker`: topic-aware chunking for RAG. An LLM groups consecutive sentences by topic,
  using llmfuse's `complete_json` for retries, failover, hedging and deadlines.
- `split_documents` (LangChain `Document`s in and out) and `chunk_text` (one string).
- Every LLM answer is checked. An invalid answer is retried, then sent to the next provider.
  Fixed-size chunks are used only if every provider fails, so no text is ever lost.
- `concurrency` limit on parallel LLM calls (per chunker).

[0.1.0]: https://github.com/AaryanBairagi/llmfuse-chunker/releases/tag/v0.1.0