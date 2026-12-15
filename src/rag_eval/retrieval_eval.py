"""Retrieval check: for each answerable golden question, did the right text come back?

A question is a hit at k when every evidence excerpt appears in the top-k chunks. Nothing here uses a
model to judge: it is a plain pass or fail, so it is cheap and repeatable.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from . import config
from .golden import GoldenQuestion, evidence_found
from .search import Retriever


@dataclass
class MethodResult:
    hits: dict[int, int] = field(default_factory=dict)            # k -> number of hits
    misses: dict[int, list[str]] = field(default_factory=dict)    # k -> ids of missed questions


def evaluate(
    retriever: Retriever,
    questions: Sequence[GoldenQuestion],
    ks: Sequence[int] = config.RETRIEVAL_KS,
    modes: Sequence[str] = config.MODES,
) -> tuple[int, dict[str, MethodResult]]:
    """Return (number of answerable questions, results per retrieval mode)."""
    answerable = [q for q in questions if q.answerable]
    results = {mode: MethodResult({k: 0 for k in ks}, {k: [] for k in ks}) for mode in modes}
    for question in answerable:
        ranked = retriever.rank_all(question.question)
        for mode in modes:
            for k in ks:
                if evidence_found(question, ranked[mode][:k]):
                    results[mode].hits[k] += 1
                else:
                    results[mode].misses[k].append(question.id)
    return len(answerable), results


def format_report(total: int, results: dict[str, MethodResult]) -> str:
    ks = sorted(next(iter(results.values())).hits)
    lines = [f"{total} answerable questions | evidence may come from any file", ""]
    for mode, result in results.items():
        cells = "   ".join(
            f"top-{k}: {result.hits[k]:2}/{total} ({100 * result.hits[k] // total}%)" for k in ks
        )
        lines.append(f"{mode:8} {cells}")
    lines.append("")
    for mode, result in results.items():
        misses = " | ".join(f"top-{k}: {', '.join(result.misses[k]) or 'none'}" for k in ks)
        lines.append(f"  {mode} misses  {misses}")
    return "\n".join(lines)
