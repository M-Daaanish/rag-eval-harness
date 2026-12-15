"""The golden set: test cases with known answers, and the rule for "did retrieval find the evidence"."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .models import Chunk
from .tabular import read_csv

EVIDENCE_SEPARATOR = " || "   # between evidence excerpts in the CSV
SOURCE_SEPARATOR = ";"        # between source files in the CSV
UNANSWERABLE = "unanswerable"


@dataclass(frozen=True)
class GoldenQuestion:
    id: str
    type: str                         # "single", "multi" or "unanswerable"
    question: str
    expected_answer: str
    source_files: tuple[str, ...]
    evidence: tuple[str, ...]         # exact excerpts from the docs that contain the answer

    @property
    def answerable(self) -> bool:
        return self.type != UNANSWERABLE

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "GoldenQuestion":
        return cls(
            id=row["id"],
            type=row["type"],
            question=row["question"],
            expected_answer=row["expected_answer"],
            source_files=tuple(f.strip() for f in row["source_file"].split(SOURCE_SEPARATOR) if f.strip()),
            evidence=tuple(p for p in row["evidence"].split(EVIDENCE_SEPARATOR) if p),
        )


def load_golden(path: Path) -> list[GoldenQuestion]:
    return [GoldenQuestion.from_row(row) for row in read_csv(path)]


def evidence_found(question: GoldenQuestion, chunks: Sequence[Chunk], strict: bool = False) -> bool:
    """True if every evidence excerpt appears in the given chunks.

    strict=True counts only chunks from the question's expected source files. The default accepts
    the same excerpt from any file, because the docs repeat some facts on several pages.
    """
    text = " ".join(
        c["text"] for c in chunks
        if not strict or c["source_file"] in question.source_files
    )
    return all(excerpt in text for excerpt in question.evidence)
