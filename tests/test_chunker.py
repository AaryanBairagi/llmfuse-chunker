import asyncio
import json
import re

import pytest
from langchain_core.documents import Document
from llmfuse import AsyncFuseClient, RetryPolicy

from llmfuse_chunker import LLMFuseChunker

FAST = RetryPolicy(max_attempts=2, jitter=False, base_delay=0.01, multiplier=1.0)
TEXT = "One. Two. Three. Four. Five. Six."


class PairingProvider:
    """A fake LLM that groups the numbered sentences in its prompt into pairs: [[1, 2], [3, 4], ...]."""

    def __init__(
        self, name: str = "groq", *, reply: str | None = None, delay: float = 0.0
    ) -> None:
        self.name = name
        self.reply = reply  # set this to send a fixed (e.g. broken) answer instead
        self.delay = delay
        self.calls = 0
        self.running = 0
        self.most_at_once = 0

    async def complete(self, prompt: str) -> str:
        self.calls += 1
        self.running += 1
        self.most_at_once = max(self.most_at_once, self.running)
        try:
            await asyncio.sleep(self.delay)
            if self.reply is not None:
                return self.reply
            n = len(re.findall(r"^\d+\. ", prompt, flags=re.MULTILINE))
            pairs = [list(range(i, min(i + 2, n + 1))) for i in range(1, n + 1, 2)]
            return "<think>easy</think> " + json.dumps({"chunks": pairs})
        finally:
            self.running -= 1


def chunker_with(*providers: PairingProvider, **settings: int) -> LLMFuseChunker:
    return LLMFuseChunker(
        AsyncFuseClient(providers=list(providers), retry=FAST), **settings
    )


def chunk(chunker: LLMFuseChunker, text: str) -> list[str]:
    return asyncio.run(chunker.chunk_text(text))


# ---------- the small building blocks ----------


def test_split_sentences_normalises_whitespace() -> None:
    assert LLMFuseChunker.split_sentences("Hi there.\n\nHow are\tyou? Fine!") == [
        "Hi there.",
        "How are you?",
        "Fine!",
    ]


def test_build_prompt_numbers_sentences_from_one() -> None:
    prompt = chunker_with(PairingProvider()).build_prompt(["A.", "B."])
    assert "1. A.\n2. B." in prompt


def test_check_groups_accepts_a_valid_answer() -> None:
    LLMFuseChunker.check_groups({"chunks": [[1, 2], [3]]}, 3)


@pytest.mark.parametrize(
    "data",
    [
        {"chunks": [[1], [3]]},  # sentence 2 missing
        {"chunks": [[1, 2], [2, 3]]},  # sentence 2 twice
        {"chunks": [[2, 1], [3]]},  # wrong order
        {"chunks": [[1, 2, 3], []]},  # empty chunk
        {"groups": [[1, 2, 3]]},  # wrong key
        {"chunks": 5},  # wrong type
    ],
)
def test_check_groups_rejects_bad_answers(data: object) -> None:
    with pytest.raises(ValueError):
        LLMFuseChunker.check_groups(data, 3)


def test_fallback_groups_are_fixed_size_and_keep_every_sentence() -> None:
    chunker = chunker_with(PairingProvider(), max_sentences=4)
    assert chunker.fallback_groups(10) == [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10]]


@pytest.mark.parametrize("setting", ["max_sentences", "window", "concurrency"])
def test_settings_must_be_at_least_one(setting: str) -> None:
    with pytest.raises(ValueError):
        chunker_with(PairingProvider(), **{setting: 0})


# ---------- chunk_text ----------


def test_chunks_follow_the_llms_grouping() -> None:
    assert chunk(chunker_with(PairingProvider()), TEXT) == [
        "One. Two.",
        "Three. Four.",
        "Five. Six.",
    ]


def test_short_text_skips_the_llm() -> None:
    groq = PairingProvider()
    assert chunk(chunker_with(groq), "Just one. And two.") == ["Just one. And two."]
    assert groq.calls == 0


def test_empty_text_gives_no_chunks() -> None:
    assert chunk(chunker_with(PairingProvider()), "   \n ") == []


def test_long_text_is_split_into_windows_and_no_text_is_lost() -> None:
    text = " ".join(f"Sentence {i}." for i in range(1, 11))
    groq = PairingProvider()
    chunks = chunk(
        chunker_with(groq, window=4), text
    )  # windows of 4, 4 and 2 sentences
    assert " ".join(chunks) == text
    assert groq.calls == 3  # one LLM call per window


def test_bad_json_fails_over_to_the_next_provider() -> None:
    broken = PairingProvider("groq", reply="sorry, no JSON today")
    good = PairingProvider("openai")
    chunker = chunker_with(broken, good)
    assert chunk(chunker, TEXT) == [
        "One. Two.",
        "Three. Four.",
        "Five. Six.",
    ]  # pairs = the LLM's grouping
    assert broken.calls == 2  # retried once, then failed over


def test_fixed_size_fallback_when_every_provider_fails() -> None:
    chunker = chunker_with(PairingProvider(reply='{"chunks": [[1]]}'), max_sentences=4)
    assert chunk(chunker, TEXT) == [
        "One. Two. Three. Four.",
        "Five. Six.",
    ]  # fixed groups of 4


def test_bugs_are_not_hidden() -> None:
    class Buggy(PairingProvider):
        async def complete(self, prompt: str) -> str:
            raise TypeError("a bug, not an LLM failure")

    with pytest.raises(TypeError):
        chunk(chunker_with(Buggy()), TEXT)


# ---------- concurrency ----------


def pages(count: int) -> list[Document]:
    return [Document(page_content=TEXT, metadata={"page": i}) for i in range(count)]


def test_concurrency_limits_llm_calls_running_at_once() -> None:
    groq = PairingProvider(delay=0.05)
    chunker = chunker_with(groq, concurrency=2)
    asyncio.run(
        chunker.split_documents(pages(6))
    )  # 6 pages at once, but only 2 LLM calls at a time
    assert groq.calls == 6
    assert groq.most_at_once == 2


def test_the_same_chunker_works_across_separate_asyncio_runs() -> None:
    chunker = chunker_with(PairingProvider(delay=0.01), concurrency=1)
    first = asyncio.run(chunker.split_documents(pages(3)))  # a new event loop...
    second = asyncio.run(chunker.split_documents(pages(3)))  # ...and another one
    assert [doc.page_content for doc in first] == [doc.page_content for doc in second]


# ---------- split_documents ----------


def test_split_documents_keeps_metadata_and_numbers_chunks() -> None:
    pages = [
        Document(page_content=TEXT, metadata={"source": "a.pdf", "page": 0}),
        Document(page_content="Seven. Eight.", metadata={"source": "a.pdf", "page": 1}),
    ]
    chunks = asyncio.run(chunker_with(PairingProvider()).split_documents(pages))
    assert [doc.page_content for doc in chunks] == [
        "One. Two.",
        "Three. Four.",
        "Five. Six.",
        "Seven. Eight.",
    ]
    assert [doc.metadata for doc in chunks] == [
        {"source": "a.pdf", "page": 0, "chunk": 0},
        {"source": "a.pdf", "page": 0, "chunk": 1},
        {"source": "a.pdf", "page": 0, "chunk": 2},
        {"source": "a.pdf", "page": 1, "chunk": 0},
    ]
