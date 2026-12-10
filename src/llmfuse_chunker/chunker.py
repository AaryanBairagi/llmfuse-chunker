import asyncio
import logging
import re
from functools import partial
from typing import Any

from langchain_core.documents import Document
from llmfuse import AsyncFuseClient, LLMFuseError

logger = logging.getLogger(__name__)

# a sentence ends at . ! or ?, followed by space, followed by a capital/digit/quote/bracket
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")

PROMPT = """
You split a document into chunks for a search engine.
Each chunk should be about a topic so that it can answer a question on its own.

Rules:
- Use every sentence number exactly once, in the original order.
- A chunk is a run of consecutive sentence numbers.
- Aim for 2 to {max_sentences} sentences per chunk.
- Reply with ONLY JSON, no explanation, like: {{"chunks": [[1, 2, 3], [4, 5]]}}

Sentences:
{numbered}
"""


class LLMFuseChunker:
    """Topic-aware text splitter. Every LLM call goes through an llmfuse AsyncFuseClient."""

    def __init__(
        self,
        client: AsyncFuseClient,
        *,
        max_sentences: int = 8,
        window: int = 40,
        concurrency: int = 3,
    ):
        if max_sentences < 1 or window < 1 or concurrency < 1:
            raise ValueError(
                "max_sentences, window, and concurrency must be positive integers"
            )
        self.client = client
        self.max_sentences = max_sentences
        self.window = window
        self.concurrency = concurrency
        self.fallback = 0
        self._semaphore: asyncio.Semaphore | None = None
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None

    @property
    def _gate(self) -> asyncio.Semaphore:
        """The concurrency limit. A Semaphore belongs to ONE event loop, so make one per loop."""
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(self.concurrency)
            self._semaphore_loop = loop
        return self._semaphore

    @staticmethod
    def split_sentences(text: str) -> list[str]:
        text = re.sub(r"\s+", " ", text).strip()
        return [s for s in SENTENCE_END.split(text) if s]

    def build_prompt(self, sentences: list[str]) -> str:
        numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(sentences, start=1))
        return PROMPT.format(max_sentences=self.max_sentences, numbered=numbered)

    def fallback_groups(self, n_sentences: int) -> list[list[int]]:
        """If every provider fails: plain fixed-size groups. Never lose text."""
        size = self.max_sentences
        return [
            list(range(first, min(first + size, n_sentences + 1)))
            for first in range(1, n_sentences + 1, size)
        ]

    @staticmethod
    def check_groups(data: Any, n_sentences: int) -> None:
        """Raise ValueError unless data is {"chunks": [[1, 2], [3, ...]]}: every number once, in order."""
        try:
            groups = data["chunks"]
            flat = [number for group in groups for number in group]
        except (KeyError, TypeError) as error:  # the LLM's JSON has the wrong shape
            raise ValueError(
                f'expected {{"chunks": [[1, 2], [3]]}}, got {data!r}'
            ) from error
        if not all(groups):
            raise ValueError(f"empty chunk in {groups}")
        if flat != list(
            range(1, n_sentences + 1)
        ):  # every number once, in order -> no gaps/dupes
            raise ValueError(f"invalid grouping {groups} for {n_sentences} sentences")

    async def _group(self, sentences: list[str]) -> list[list[int]]:
        prompt = self.build_prompt(sentences)
        async with self._gate:
            try:
                data = await self.client.complete_json(
                    prompt,
                    validate=partial(self.check_groups, n_sentences=len(sentences)),
                )
            except LLMFuseError as error:  # every provider failed (or the deadline hit)
                logger.warning("LLMFuse failed to group sentences: %s", error)
                return self.fallback_groups(len(sentences))

        groups: list[list[int]] = data["chunks"]
        return groups

    async def chunk_text(self, text: str) -> list[str]:
        """Split a single string into topic-sized chunks."""
        # STEP 1 : Split the text into sentences
        sentences = self.split_sentences(text)
        if len(sentences) <= 2:  # too short to be worth an LLM call
            return [" ".join(sentences)] if sentences else []

        # STEP 2 : Group all the sentences into a list
        info_on_page: list[str] = []

        for start in range(0, len(sentences), self.window):
            part = sentences[start : start + self.window]

            for group in await self._group(part):
                info_on_page.append(
                    " ".join(part[n - 1] for n in group)
                )  # numbers are 1-based

        return info_on_page

    async def split_documents(self, pages: list[Document]) -> list[Document]:
        """Drop-in for a LangChain splitter's split_documents(), but you must `await` it."""
        per_page_info = await asyncio.gather(
            *(self.chunk_text(p.page_content) for p in pages)
        )  # extracts all the information from the page

        chunks: list[Document] = []

        for page, texts in zip(pages, per_page_info):
            for i, text in enumerate(texts):
                chunks.append(
                    Document(page_content=text, metadata={**page.metadata, "chunk": i})
                )

        return chunks
