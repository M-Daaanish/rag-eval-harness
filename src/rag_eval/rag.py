"""The chatbot: retrieve chunks, then ask the model to answer from them only."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from . import config, ollama
from .models import IndexedChunk
from .search import Retriever

REFUSAL = "I don't know based on the documentation."

SYSTEM_PROMPT = f"""You answer questions about the Playwright documentation.
Use ONLY the context provided below the question.
If the context does not contain the answer, reply exactly: {REFUSAL}
Keep the answer short."""

ChatFn = Callable[..., str]


@dataclass
class Answer:
    text: str
    chunks: list[IndexedChunk]

    @property
    def refused(self) -> bool:
        return is_refusal(self.text)


def is_refusal(text: str) -> bool:
    """True if the reply says the docs do not contain the answer."""
    return REFUSAL.rstrip(".").lower() in text.lower()


def format_context(chunks: list[IndexedChunk]) -> str:
    """The retrieved chunks as one block of text, each tagged with its source file."""
    return "\n\n---\n\n".join(f"[{c['source_file']}]\n{c['text']}" for c in chunks)


def chunk_labels(chunks: list[IndexedChunk]) -> str:
    """'file | section; file | section' for display and for checking that retrieval is unchanged."""
    return "; ".join(f"{c['source_file']} | {c['section']}" for c in chunks)


def answer(
    question: str,
    retriever: Retriever,
    k: int = config.TOP_K,
    mode: str = config.DEFAULT_MODE,
    chat_fn: ChatFn = ollama.chat,
) -> Answer:
    chunks = retriever.retrieve(question, k=k, mode=mode)
    prompt = f"Context:\n{format_context(chunks)}\n\nQuestion: {question}"
    return Answer(chat_fn(SYSTEM_PROMPT, prompt), chunks)
