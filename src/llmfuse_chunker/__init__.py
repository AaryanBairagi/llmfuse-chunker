"""Topic-aware chunking for RAG, built on llmfuse."""

import logging
from importlib.metadata import version

from llmfuse_chunker.chunker import PROMPT, LLMFuseChunker

logging.getLogger(__name__).addHandler(
    logging.NullHandler()
)  # libraries stay quiet unless the app turns logging on

__all__ = ["PROMPT", "LLMFuseChunker"]

__version__ = version("llmfuse-chunker")
