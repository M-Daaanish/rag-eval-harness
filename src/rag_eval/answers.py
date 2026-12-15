"""Run every golden question through the chatbot and save the answers for labeling and judging."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from . import config
from .golden import GoldenQuestion
from .rag import ChatFn, answer, chunk_labels
from .search import Retriever
from .tabular import write_csv

ANSWER_FIELDS = [
    "id", "type", "to_label", "question", "expected_answer", "app_answer",
    "said_dont_know", "chunks_used", "label", "note",
]

# Labels a person writes in the 'label' column (see README):
LABELS = ("correct", "partly", "wrong", "refused")


def pick_rows_to_label(questions: Sequence[GoldenQuestion]) -> set[str]:
    """20 questions worth labeling by hand: every 3rd single, every 2nd multi, all unanswerable."""
    by_type: dict[str, list[str]] = {"single": [], "multi": [], "unanswerable": []}
    for q in questions:
        by_type.setdefault(q.type, []).append(q.id)
    return set(by_type["single"][::3]) | set(by_type["multi"][::2]) | set(by_type["unanswerable"])


def run_answers(
    questions: Sequence[GoldenQuestion],
    retriever: Retriever,
    k: int = config.TOP_K,
    mode: str = config.DEFAULT_MODE,
    chat_fn: ChatFn | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> list[dict[str, str]]:
    """Answer every question. Returns one row per question, with empty label columns for a person."""
    to_label = pick_rows_to_label(questions)
    extra = {"chat_fn": chat_fn} if chat_fn else {}
    rows = []
    for number, question in enumerate(questions, start=1):
        result = answer(question.question, retriever, k=k, mode=mode, **extra)
        if progress:
            progress(number, len(questions), question.id)
        rows.append({
            "id": question.id,
            "type": question.type,
            "to_label": "yes" if question.id in to_label else "",
            "question": question.question,
            "expected_answer": question.expected_answer,
            "app_answer": result.text,
            "said_dont_know": "yes" if result.refused else "",
            "chunks_used": chunk_labels(result.chunks),
            "label": "",
            "note": "",
        })
    return rows


def save_answers(rows: list[dict[str, str]], path: Path) -> None:
    write_csv(path, rows, ANSWER_FIELDS)
