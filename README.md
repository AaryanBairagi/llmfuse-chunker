<div align="center">

# llmfuse-chunker

**Topic-aware chunking for RAG.**
<br/>
An LLM decides which sentences belong together · Every answer validated · Retries, failover and deadlines from llmfuse · No text ever lost.

[![CI](https://github.com/AaryanBairagi/llmfuse-chunker/actions/workflows/ci.yml/badge.svg)](https://github.com/AaryanBairagi/llmfuse-chunker/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/llmfuse-chunker?color=2A6DB2)](https://pypi.org/project/llmfuse-chunker/)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-22C55E)](https://github.com/AaryanBairagi/llmfuse-chunker/blob/main/LICENSE)
[![Built on llmfuse](https://img.shields.io/badge/built%20on-llmfuse-2A6DB2)](https://github.com/AaryanBairagi/llmfuse)
[![Typed](https://img.shields.io/badge/typing-mypy%20checked-2A6DB2)](https://mypy-lang.org)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Status](https://img.shields.io/badge/status-alpha-F59E0B)](#roadmap)

**[Quickstart](#quickstart) · [Guides](#guides) · [API Reference](#api-reference) · [Troubleshooting](#troubleshooting) · [Report a Bug](https://github.com/AaryanBairagi/llmfuse-chunker/issues)**

</div>

```python
from llmfuse import AsyncFuseClient, as_async
from llmfuse.providers import GroqProvider, OpenAIProvider
from llmfuse_chunker import LLMFuseChunker

client = AsyncFuseClient(providers=[as_async(GroqProvider(model="...")), as_async(OpenAIProvider(model="..."))])
chunker = LLMFuseChunker(client)

chunks = await chunker.split_documents(pages)  # LangChain Documents in, Documents out
```

Fixed-size splitters cut your text every N characters, often in the middle of a topic. `llmfuse-chunker`
asks an LLM to group **consecutive sentences by topic** instead, so each chunk can answer a question on
its own. Every call goes through [llmfuse](https://github.com/AaryanBairagi/llmfuse), so a rate-limited,
slow or broken provider never stops your ingestion pipeline.

> [!NOTE]
> **llmfuse-chunker is in alpha (`0.1.0`).** It is fully tested offline across Python 3.10–3.13, but the
> public API may still change before `1.0`. See the [changelog](CHANGELOG.md).

---

## Table of Contents

- [Why llmfuse-chunker?](#why-llmfuse-chunker)
- [Features](#features)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [How It Works](#how-it-works)
- [Guides](#guides)
  - [Chunk a PDF](#1-chunk-a-pdf)
  - [Chunk plain text](#2-chunk-plain-text)
  - [Tune chunk size](#3-tune-chunk-size)
  - [Control speed and rate limits](#4-control-speed-and-rate-limits)
  - [See when fallbacks happen](#5-see-when-fallbacks-happen)
  - [Use it in Jupyter, FastAPI or scripts](#6-use-it-in-jupyter-fastapi-or-scripts)
  - [Customise the prompt](#7-customise-the-prompt)
  - [Test your pipeline without API keys](#8-test-your-pipeline-without-api-keys)
- [Choosing a Model](#choosing-a-model)
- [Cost](#cost)
- [API Reference](#api-reference)
- [Troubleshooting](#troubleshooting)
- [Design Principles](#design-principles)
- [Known Limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Security and Privacy](#security-and-privacy)
- [License](#license)

---

## Why llmfuse-chunker?

Retrieval is only as good as its chunks. A chunk that mixes two topics matches neither question well,
and a topic cut in half loses its context.

```text
"The heap stores all objects. It is shared by all threads. The garbage collector frees unused
 objects. HashMap stores key-value pairs in buckets. Collisions form a linked list."

Fixed-size splitter (every 90 characters):
  chunk 1: The heap stores all objects. It is shared by all threads. The garbage collector frees unus
  chunk 2: ed objects. HashMap stores key-value pairs in buckets. Collisions form a linked list.

llmfuse-chunker:
  chunk 1: The heap stores all objects. It is shared by all threads. The garbage collector frees unused objects.
  chunk 2: HashMap stores key-value pairs in buckets. Collisions form a linked list.
```

| Asking an LLM to write the chunks | llmfuse-chunker |
|---|---|
| The model copies your text into its reply, so it can drop, change or invent words | The model returns **sentence numbers only**; every chunk is built from your original sentences |
| A malformed or wrong answer crashes the pipeline or silently loses text | Every answer is **validated**; a bad one is retried, then sent to the next provider |
| One provider outage or rate limit stops a 500-page ingestion job | Retries, circuit breakers, rate limiting and failover come from **llmfuse** |
| One slow response holds up the whole job | Pages run **concurrently**, with optional deadlines and hedged requests |
| When everything fails, the document is skipped | Falls back to **fixed-size chunks**, so no text is ever lost |
| Custom output format you have to adapt | **Drop-in** for a LangChain splitter: `Document`s in, `Document`s out |

---

## Features

| Feature | What it gives you |
|---|---|
| **Topic-aware chunks** | Consecutive sentences are grouped by topic, so each chunk is about one thing. |
| **Numbers, not text** | The model answers `{"chunks": [[1, 2], [3]]}`. Its reply is tiny and cheap, and it can't alter your document. |
| **Validated answers** | Each sentence must be used exactly once, in order, with no empty chunks. Anything else is rejected and retried. |
| **Reliability from llmfuse** | Retries with backoff, multi-provider failover, circuit breakers, rate limiting, deadlines and hedged requests. |
| **Never loses text** | If every provider fails, that part of the text is split into fixed-size chunks instead. |
| **LangChain drop-in** | `split_documents` keeps each page's metadata and adds a `"chunk"` number. Works with any vector store. |
| **Concurrent** | Pages are chunked in parallel, with a cap on how many LLM calls run at once. |
| **Long documents** | Long texts are sent in windows of sentences, so no prompt grows too large. |
| **Reasoning models supported** | `<think>…</think>` blocks and text around the JSON are ignored. |
| **Quiet by default** | Logs a warning on fallback, but only if your app turns logging on. |
| **Fully typed** | Ships `py.typed`; checked with mypy. |

---

## Installation

**Requirements:** Python 3.10 or newer.

```bash
# pip
pip install llmfuse-chunker

# uv
uv add llmfuse-chunker
```

This also installs [`llmfuse`](https://pypi.org/project/llmfuse/) (0.3.0 or newer) and `langchain-core`.

> [!TIP]
> The package is installed as `llmfuse-chunker` (with a dash) and imported as `llmfuse_chunker` (with an underscore).

---

## Quickstart

### Step 1: Get API keys

You need a key for at least one LLM provider. Two or more give you failover.

| Provider | Where to get a key | Free tier |
|---|---|---|
| Groq | [console.groq.com](https://console.groq.com) | Yes |
| Google Gemini | [Google AI Studio](https://aistudio.google.com) | Yes |
| OpenAI | [platform.openai.com](https://platform.openai.com) | Paid |
| Anthropic | [platform.claude.com](https://platform.claude.com) | Paid |

Any provider supported by llmfuse works, including local models through Ollama.
See [llmfuse's supported providers](https://github.com/AaryanBairagi/llmfuse#supported-providers).

### Step 2: Configure your environment

Create a `.env` file in your project (and add it to `.gitignore`):

```dotenv
GROQ_API_KEY=your-groq-key
GEMINI_API_KEY=your-gemini-key

# Model IDs change often. Copy current ones from each provider's docs or console.
GROQ_MODEL=your-groq-model-id
GEMINI_MODEL=your-gemini-model-id
```

> [!WARNING]
> Never commit `.env`. Treat a key that was ever pushed to a public repository as leaked and revoke it immediately.

### Step 3: Chunk your first text

```python
# main.py
import asyncio
import os

from llmfuse import AsyncFuseClient, as_async
from llmfuse.providers import GeminiProvider, GroqProvider

from llmfuse_chunker import LLMFuseChunker

TEXT = (
    "The heap stores all objects. It is shared by all threads. "
    "The garbage collector frees unused objects. "
    "HashMap stores key-value pairs in buckets. Collisions form a linked list."
)


async def main() -> None:
    client = AsyncFuseClient(
        providers=[
            as_async(GroqProvider(model=os.environ["GROQ_MODEL"])),      # tried first
            as_async(GeminiProvider(model=os.environ["GEMINI_MODEL"])),  # fallback
        ],
    )
    chunker = LLMFuseChunker(client)

    for number, chunk in enumerate(await chunker.chunk_text(TEXT), start=1):
        print(f"chunk {number}: {chunk}")


asyncio.run(main())
```

Run it with the environment loaded:

```bash
uv run --env-file .env python main.py
```

Example output:

```text
chunk 1: The heap stores all objects. It is shared by all threads. The garbage collector frees unused objects.
chunk 2: HashMap stores key-value pairs in buckets. Collisions form a linked list.
```

---

## How It Works

```mermaid
flowchart TD
    A["split_documents(pages)"] --> B["chunk_text(page)<br/><i>every page in parallel</i>"]
    B --> C["split_sentences<br/><i>text → sentences</i>"]
    C --> D["one window of up to 40 sentences<br/><i>windows run one after another</i>"]
    D --> E["build_prompt<br/><i>1. … 2. … 3. …</i>"]
    E --> F["client.complete_json<br/><i>llmfuse: retries, failover, deadline</i>"]
    F --> G{"check_groups<br/>valid answer?"}
    G -->|"yes"| H["join each group's sentences<br/>into one chunk"]
    G -->|"no"| F
    F -->|"every provider failed"| I["fallback_groups<br/><i>fixed-size chunks</i>"]
    I --> H
```

| Step | What happens |
|---|---|
| `split_sentences` | Normalises whitespace (PDF line breaks, tabs) and splits after `.`, `!` or `?` followed by a capital letter, digit, quote or bracket. |
| Windows | Long texts are sent `window` sentences at a time, so prompts stay small. |
| `build_prompt` | Numbers the sentences and asks for JSON like `{"chunks": [[1, 2, 3], [4, 5]]}`. |
| `complete_json` | llmfuse finds the JSON in the reply (ignoring `<think>` blocks and extra text) and handles retries, failover, rate limits and deadlines. |
| `check_groups` | Runs **inside** each attempt. A wrong answer counts as a failed attempt, so llmfuse retries it and then fails over. |
| `fallback_groups` | Only if every provider failed: fixed-size groups of `max_sentences` sentences. |

### What the model sees and returns

```text
Sentences:                                            Model's reply:
1. The heap stores all objects.                       {"chunks": [[1, 2, 3], [4, 5]]}
2. It is shared by all threads.
3. The garbage collector frees unused objects.        → chunk 1 = sentences 1, 2, 3
4. HashMap stores key-value pairs in buckets.         → chunk 2 = sentences 4, 5
5. Collisions form a linked list.
```

### What counts as a valid answer

| Model's reply (for 3 sentences) | Accepted? | Why |
|---|---|---|
| `{"chunks": [[1, 2], [3]]}` | ✓ | Every sentence once, in order |
| `{"chunks": [[1], [3]]}` | ✗ | Sentence 2 is missing |
| `{"chunks": [[1, 2], [2, 3]]}` | ✗ | Sentence 2 is used twice |
| `{"chunks": [[2, 1], [3]]}` | ✗ | Out of order |
| `{"chunks": [[1, 2, 3], []]}` | ✗ | Empty chunk |
| `{"groups": [[1, 2, 3]]}` | ✗ | Wrong key |
| `Sure! Here you go…` (no JSON) | ✗ | No JSON object |

Every rejected reply is retried and then failed over, exactly like an HTTP 503.

---

## Guides

### 1. Chunk a PDF

```bash
uv add pypdf langchain-community
```

```python
from langchain_community.document_loaders import PyPDFLoader

pages = PyPDFLoader("paper.pdf").load()          # one Document per page
chunks = await chunker.split_documents(pages)

print(chunks[0].metadata)  # {'source': 'paper.pdf', 'page': 0, ..., 'chunk': 0}
```

Each chunk keeps every metadata field of its page and adds `"chunk"`, its position within that page
(starting at `0`). The result goes straight into any LangChain vector store:

```python
vector_store = Chroma.from_documents(chunks, embeddings)
```

A complete retrieve-and-answer example with citations is in [`examples/rag_pdf.py`](examples/rag_pdf.py).

### 2. Chunk plain text

```python
chunks: list[str] = await chunker.chunk_text(long_string)
```

Texts of one or two sentences skip the LLM and come back as a single chunk. Empty text gives `[]`.

### 3. Tune chunk size

```python
chunker = LLMFuseChunker(client, max_sentences=5, window=30)
```

| Option | Effect |
|---|---|
| `max_sentences` | Soft upper limit the model is asked to respect (it aims for 2 to `max_sentences` per chunk). Also the size of fallback chunks. Smaller values give more, tighter chunks. |
| `window` | The most sentences sent in one LLM call. Larger windows give the model more context but make longer prompts. |

### 4. Control speed and rate limits

Two settings work together:

```python
client = AsyncFuseClient(
    providers=[...],
    requests_per_minute=30,  # llmfuse: paces calls before the provider returns HTTP 429
    timeout=60.0,            # llmfuse: each LLM call gives up after 60 s in total, then falls back
    hedge_after=10.0,        # llmfuse: no answer after 10 s? ask the next provider too
)
chunker = LLMFuseChunker(client, concurrency=3)  # at most 3 LLM calls in flight from this chunker
```

- **`concurrency`** caps how many calls this chunker runs at once. All pages start together, but only
  `concurrency` of them talk to the LLM at any moment.
- **`requests_per_minute`, `timeout` and `hedge_after`** are llmfuse settings. They apply to every call
  the chunker makes. See the [llmfuse guides](https://github.com/AaryanBairagi/llmfuse#guides).

> [!TIP]
> On a free tier, start with `concurrency=2` and a `requests_per_minute` a little below your plan's limit.
> Raise them once you see no rate-limit errors.

### 5. See when fallbacks happen

When every provider fails for a window, the chunker logs a **warning** on the `llmfuse_chunker` logger and
uses fixed-size chunks. Like any well-behaved library, it stays silent unless your app turns logging on:

```python
import logging

logging.basicConfig(level=logging.WARNING)
```

If many chunks look evenly sized, turn this on first: it tells you why the LLM calls are failing.

### 6. Use it in Jupyter, FastAPI or scripts

The chunker is async, so its methods are awaited:

| Where | How |
|---|---|
| Jupyter / IPython | `chunks = await chunker.split_documents(pages)` directly in a cell |
| FastAPI, or any `async def` | `chunks = await chunker.split_documents(pages)` |
| Plain script | Put your code in `async def main()` and call `asyncio.run(main())` |

One chunker can be reused across separate `asyncio.run(...)` calls.

### 7. Customise the prompt

The default prompt is exported as `PROMPT`. To add domain instructions, override `build_prompt`:

```python
from llmfuse_chunker import LLMFuseChunker


class ContractChunker(LLMFuseChunker):
    def build_prompt(self, sentences: list[str]) -> str:
        return "Keep each clause and its exceptions together.\n\n" + super().build_prompt(sentences)
```

Keep the reply format unchanged: the answer is still validated as `{"chunks": [[...], ...]}`.

### 8. Test your pipeline without API keys

llmfuse ships fake providers, so your tests run offline, instantly and for free:

```python
import asyncio

from llmfuse import AsyncFuseClient, ProviderError
from llmfuse.testing import FakeAsyncProvider

from llmfuse_chunker import LLMFuseChunker


def test_chunks_follow_the_model() -> None:
    fake = FakeAsyncProvider("fake", reply='{"chunks": [[1, 2], [3]]}')
    chunker = LLMFuseChunker(AsyncFuseClient(providers=[fake]))

    chunks = asyncio.run(chunker.chunk_text("Cats purr. Cats nap. Dogs bark."))

    assert chunks == ["Cats purr. Cats nap.", "Dogs bark."]


def test_falls_back_when_the_provider_is_down() -> None:
    down = FakeAsyncProvider("down", errors=[ProviderError("HTTP 401", retryable=False)])
    chunker = LLMFuseChunker(AsyncFuseClient(providers=[down]), max_sentences=2)

    chunks = asyncio.run(chunker.chunk_text("Cats purr. Cats nap. Dogs bark."))

    assert chunks == ["Cats purr. Cats nap.", "Dogs bark."]  # fixed groups of 2
```

---

## Choosing a Model

Grouping numbered sentences is an easy task, so a **small, fast model** is usually the best choice:
cheaper, quicker and less likely to hit rate limits.

| Tip | Why |
|---|---|
| Use a fast model first, a stronger one as fallback | Most windows are answered cheaply; hard ones still succeed |
| Reasoning models work | `<think>…</think>` and text around the JSON are ignored |
| Give the provider enough `max_tokens` | Reasoning models can spend many tokens thinking before the JSON |
| Local models work too | Any OpenAI-compatible server (e.g. Ollama) through llmfuse |

---

## Cost

About **one LLM call per page** for typical pages (one call per `window` sentences), plus any retries or
hedges. Pages with one or two sentences make no call at all.

| Document | Approximate LLM calls |
|---|---|
| 10-page PDF, ~30 sentences per page | ~10 |
| 100-page PDF, ~30 sentences per page | ~100 |
| One 400-sentence text with `window=40` | ~10 |

The reply is only a list of numbers, so output tokens stay small. Most of the cost is the input: your text.

---

## API Reference

### `LLMFuseChunker`

```python
LLMFuseChunker(client, max_sentences=8, window=40, concurrency=3)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `client` | `AsyncFuseClient` | **required** | Makes the LLM calls. Its retries, rate limits, deadline and hedging all apply. |
| `max_sentences` | `int` | `8` | Soft upper limit per chunk, given to the model. Also the size of fallback chunks. |
| `window` | `int` | `40` | The most sentences sent in one LLM call. |
| `concurrency` | `int` | `3` | The most LLM calls this chunker runs at once. |

All three numbers must be at least `1`; otherwise a `ValueError` is raised.

| Method | Returns | Description |
|---|---|---|
| `await split_documents(documents)` | `list[Document]` | Chunk LangChain documents in parallel. Each chunk keeps its document's metadata plus `"chunk": i`. |
| `await chunk_text(text)` | `list[str]` | Chunk one string. |

### Building blocks

These are public so you can test, reuse or override them:

| Member | Returns | Description |
|---|---|---|
| `LLMFuseChunker.split_sentences(text)` | `list[str]` | Static. Normalise whitespace and split into sentences. |
| `build_prompt(sentences)` | `str` | Number the sentences and fill in `PROMPT`. Override to customise. |
| `LLMFuseChunker.check_groups(data, n_sentences)` | `None` | Static. Raise `ValueError` unless `data` is a valid grouping of `n_sentences` sentences. |
| `fallback_groups(n_sentences)` | `list[list[int]]` | Fixed-size groups, e.g. `[[1, 2, 3, 4], [5, 6]]`. |
| `PROMPT` | `str` | The default prompt template, with `{max_sentences}` and `{numbered}` placeholders. |

---

## Troubleshooting

<details>
<summary><b><code>ModuleNotFoundError: No module named 'llmfuse_chunker'</code></b></summary>

<br/>

The package isn't installed in the environment running your code. Install it with a dash, then import
it with an underscore:

```bash
uv add llmfuse-chunker
uv run python main.py
```

```python
from llmfuse_chunker import LLMFuseChunker
```

If you use a virtual environment, make sure it is the active one (`which python` should point inside it).

</details>

<details>
<summary><b><code>SyntaxError: 'await' outside function</code></b></summary>

<br/>

In a plain script, `await` only works inside an `async def`. Wrap your code:

```python
import asyncio


async def main() -> None:
    chunks = await chunker.split_documents(pages)


asyncio.run(main())
```

</details>

<details>
<summary><b><code>RuntimeError: asyncio.run() cannot be called from a running event loop</code></b></summary>

<br/>

You are in Jupyter or another async environment that already runs an event loop. Don't use `asyncio.run`;
just `await` directly in the cell:

```python
chunks = await chunker.split_documents(pages)
```

</details>

<details>
<summary><b>Chunks are all the same size and don't follow topics</b></summary>

<br/>

Every provider failed, so the chunker used its fixed-size fallback. Turn on logging to see why:

```python
import logging

logging.basicConfig(level=logging.WARNING)
```

Common causes: a missing or wrong API key, an outdated model ID, the environment not loaded
(`uv run --env-file .env ...`), or a `timeout` that is too short for your model.

</details>

<details>
<summary><b>Lots of rate-limit errors (HTTP 429)</b></summary>

<br/>

Lower `concurrency` on the chunker, and set `requests_per_minute` on the `AsyncFuseClient` a little below
your plan's limit. See [Control speed and rate limits](#4-control-speed-and-rate-limits).

</details>

<details>
<summary><b><code>ValueError</code> when creating the chunker</b></summary>

<br/>

`max_sentences`, `window` and `concurrency` must all be at least `1`. A `concurrency` of `0` would make
every call wait forever, so it is rejected up front.

</details>

---

## Design Principles

| Principle | Decision |
|---|---|
| **The model never writes your text** | It returns sentence numbers only. Every chunk is built from your original sentences. |
| **Trust nothing the model says** | Every answer is validated: each sentence exactly once, in order, no empty chunks. |
| **Bad output is a failure** | A wrong answer is retried and failed over like an HTTP 503, not passed on. |
| **Never lose text** | If every provider fails, fixed-size chunks are used, so nothing is dropped. |
| **Never hide bugs** | Only llmfuse errors trigger the fallback. A bug in your code (e.g. a `TypeError`) is raised, not covered up. |
| **Don't reinvent reliability** | Retries, failover, rate limits, deadlines and hedging all come from llmfuse. |
| **Bounded load** | A concurrency cap protects your rate limits, and windows keep every prompt small. |
| **Libraries stay quiet** | Warnings are logged through a `NullHandler`; your app decides what is shown. |
| **Drop-in** | Same shape as a LangChain splitter, so existing pipelines change one line. |

---

## Known Limitations

| Area | Current behaviour |
|---|---|
| Page breaks | Each document (e.g. each PDF page) is chunked on its own, so a topic continuing onto the next page becomes two chunks. |
| Window edges | Texts longer than `window` sentences are cut into windows first; a topic can be split at a window edge. |
| Sentence splitting | A simple rule: a split happens after `.`, `!` or `?` followed by a capital letter, digit, quote or bracket. Abbreviations like "Dr. Smith" are split too. |
| Chunk size | Measured in sentences, not tokens. One very long sentence still makes a long chunk. |
| Async only | Methods must be awaited; there is no synchronous wrapper yet. |
| Language | The sentence rule is designed for English-like punctuation. |

---

## Roadmap

- [x] Topic-aware chunking with validated answers
- [x] Reliability through llmfuse (`complete_json`)
- [x] Fixed-size fallback, so no text is lost
- [x] LangChain `split_documents` drop-in
- [x] Concurrency limit, safe across event loops
- [x] First PyPI release (`0.1.0`)
- [ ] Chunks that can continue across page breaks
- [ ] Better sentence splitting (abbreviations)
- [ ] Token-based size limits
- [ ] Synchronous wrapper

Have an idea? [Open a feature request](https://github.com/AaryanBairagi/llmfuse-chunker/issues).

---

## Contributing

Contributions are welcome. To set up a development environment:

```bash
git clone https://github.com/AaryanBairagi/llmfuse-chunker
cd llmfuse-chunker
uv sync                     # creates .venv and installs dev tools from uv.lock
```

| Task | Command |
|---|---|
| Run the test suite (offline) | `uv run pytest` |
| Format | `uv run ruff format .` |
| Lint | `uv run ruff check .` |
| Type-check | `uv run mypy src` |
| Try it on a real PDF | `uv run --env-file .env examples/rag_pdf.py paper.pdf "Your question"` |

**Before opening a pull request:**

- [ ] New behaviour is covered by tests (use fake providers, not real network calls)
- [ ] `pytest`, `ruff check` and `mypy` all pass
- [ ] Public API changes are reflected in this README

---

## Security and Privacy

- **Your document text is sent to the LLM providers you configure.** For confidential documents, use a
  provider whose data policy you accept, or a local model through Ollama.
- API keys are handled by llmfuse: read from arguments or environment variables, and **never** included in error messages.
- Keep keys in `.env` (git-ignored) or a secrets manager, never in source code.
- To report a security issue, please contact the maintainer privately through GitHub rather than opening a public issue.

---

## Related

- [**llmfuse**](https://github.com/AaryanBairagi/llmfuse): the reliability layer this package is built on.
  Retries, circuit breakers, rate limiting, failover, deadlines, hedging and validated JSON for any LLM call.

---

## License

Released under the [MIT License](https://github.com/AaryanBairagi/llmfuse-chunker/blob/main/LICENSE). © 2026 [Aaryan Bairagi](https://github.com/AaryanBairagi)

<div align="center">

<sub>If llmfuse-chunker improved your retrieval, consider giving the repository a ⭐</sub>

</div>