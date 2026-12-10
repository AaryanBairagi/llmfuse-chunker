"""Ask a question about a PDF: llmfuse-chunker splits it, Chroma retrieves, llmfuse answers.

Extra packages for this example only:
    uv add --dev pypdf langchain-community langchain-chroma langchain-huggingface

Run:
    uv run --env-file .env examples/rag_pdf.py paper.pdf "What is the main result?"
"""

import asyncio
import os
import sys

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from llmfuse import (
    AllProvidersFailedError,
    AsyncFuseClient,
    DeadlineExceededError,
    as_async,
    strip_thinking,
)
from llmfuse.providers import AnthropicProvider, GroqProvider, OpenAIProvider

from llmfuse_chunker import LLMFuseChunker

ANSWER_PROMPT = """Answer the question using ONLY the context below.
Cite the passages you used like [1] or [2].
If the answer is not in the context, reply: I don't know based on this PDF.

Context:
{context}

Question: {question}
Answer:"""


async def main(pdf_path: str, question: str) -> None:
    client = AsyncFuseClient(
        providers=[
            as_async(GroqProvider(model=os.environ["GROQ_MODEL"], max_tokens=4096)),
            as_async(OpenAIProvider(model=os.environ["OPENAI_MODEL"], max_tokens=4096)),
            as_async(
                AnthropicProvider(model=os.environ["ANTHROPIC_MODEL"], max_tokens=4096)
            ),
        ],
        max_wait=10.0,
        requests_per_minute=20,
        hedge_after=5.0,
    )

    # R: load, chunk (LLM), embed, retrieve
    pages = PyPDFLoader(pdf_path).load()
    chunker = LLMFuseChunker(client)
    chunks = await chunker.split_documents(pages)
    print(f"pages: {len(pages)}, chunks: {len(chunks)}")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    retrieved = (
        Chroma.from_documents(chunks, embeddings)
        .as_retriever(search_kwargs={"k": 3})
        .invoke(question)
    )

    # G: answer from the retrieved chunks only
    context = "\n\n".join(
        f"[{i}] (page {doc.metadata.get('page', 0) + 1})\n{doc.page_content}"
        for i, doc in enumerate(retrieved, start=1)
    )
    try:
        response = await client.complete(
            ANSWER_PROMPT.format(context=context, question=question), timeout=60
        )
    except (AllProvidersFailedError, DeadlineExceededError) as error:
        print("Every provider failed:")
        for provider_name, reason in error.errors.items():
            print(f"  {provider_name}: {reason}")
        sys.exit(1)

    print("\n" + strip_thinking(response.text))
    print(f"\n(answered by: {response.provider})")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2]))
