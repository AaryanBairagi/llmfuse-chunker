"""Smoke test for a built wheel: does the installed package import and chunk text?

Run it against the wheel, not the source tree:

    uv build
    uv run --isolated --no-project --with dist/llmfuse_chunker-*.whl python scripts/smoke_test.py

It uses a fake provider, so it needs no API keys and makes no network calls.
"""

import asyncio
import json
import re
from importlib.resources import files
from pathlib import Path

from langchain_core.documents import Document
from llmfuse import AsyncFuseClient

import llmfuse_chunker
from llmfuse_chunker import PROMPT, LLMFuseChunker


class PairingProvider:
    """A fake LLM that groups the numbered sentences in its prompt into pairs."""

    name = "fake"

    async def complete(self, prompt: str) -> str:
        n = len(re.findall(r"^\d+\. ", prompt, flags=re.MULTILINE))
        pairs = [list(range(i, min(i + 2, n + 1))) for i in range(1, n + 1, 2)]
        return json.dumps({"chunks": pairs})


def main() -> None:
    location = Path(llmfuse_chunker.__file__)
    assert "site-packages" in location.parts, (
        f"imported from the source tree: {location}"
    )
    assert files("llmfuse_chunker").joinpath("py.typed").is_file(), "py.typed missing"
    assert "{max_sentences}" in PROMPT

    chunker = LLMFuseChunker(AsyncFuseClient(providers=[PairingProvider()]))
    pages = [Document(page_content="One. Two. Three. Four.", metadata={"page": 0})]
    chunks = asyncio.run(chunker.split_documents(pages))

    assert [c.page_content for c in chunks] == ["One. Two.", "Three. Four."], chunks
    assert [c.metadata for c in chunks] == [
        {"page": 0, "chunk": 0},
        {"page": 0, "chunk": 1},
    ]
    print(f"OK: llmfuse-chunker {llmfuse_chunker.__version__} from {location.parent}")


if __name__ == "__main__":
    main()
