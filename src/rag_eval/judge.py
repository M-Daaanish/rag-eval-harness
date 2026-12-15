"""Grade the chatbot's answers with a local model, and check the grader against human labels.

Two model checks per answer that is not a refusal:
  correctness  : does the answer agree with the expected answer?   correct / partly / wrong
  faithfulness : is every claim in the answer supported by the retrieved chunks?
                 The answer is cut into claims and each claim is checked on its own (YES / NO).
A refusal is detected by text, not by the model. An unanswerable question that got a real answer
is "wrong" by definition. Small local models are noisy graders, which is why the grader is measured
against human labels (see summarize).
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from . import config, ollama
from .golden import UNANSWERABLE
from .rag import chunk_labels, format_context, is_refusal
from .search import Retriever

ChatFn = Callable[..., str]

CORRECTNESS_PROMPT = """You grade an answer against a reference answer.
Steps:
1. List the key facts in the reference answer.
2. For each key fact say whether the answer has it, misses it, or contradicts it. Extra true detail in the answer is fine and does not lower the grade.
3. Finish with one last line: VERDICT: CORRECT, VERDICT: PARTLY or VERDICT: WRONG.
CORRECT = every key fact is in the answer and nothing contradicts the reference.
PARTLY = some key facts are in the answer but one is missing, or a wrong detail is added.
WRONG = the key facts are missing or contradicted, or the answer is about something else.
Example: reference "Port 8080." answer "It runs on 8080 by default and you can change it." -> CORRECT (extra detail is fine).
Example: reference "Install with npm, then run init." answer "Install with npm." -> PARTLY (a key step is missing).
Example: reference "Port 8080." answer "Port 3000." -> WRONG."""

CLAIM_PROMPT = """You check one claim against a context.
Reply YES if the claim is stated in the context or follows directly from it.
Reply NO if the claim is not in the context or contradicts it.
Reply with exactly one word: YES or NO."""

GRADES = ("correct", "partly", "wrong")


# --- parsing and splitting (pure functions, tested without a model) -------------------------------

def split_claims(answer_text: str) -> list[str]:
    """Cut an answer into claims: each sentence or bullet, and each code block as one claim."""
    claims: list[str] = []
    code: list[str] = []
    in_code = False
    for line in answer_text.split("\n"):
        if line.strip().startswith("```"):
            if in_code:
                claims.append("Code example:\n" + "\n".join(code))
                code = []
            in_code = not in_code
            continue
        if in_code:
            code.append(line)
            continue
        line = re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", line).strip()   # drop a list marker, keep numbers in text
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            if len(sentence.split()) >= 3:
                claims.append(sentence)
    if code:                                                         # a code block that was never closed
        claims.append("Code example:\n" + "\n".join(code))
    return claims


def parse_yes_no(reply: str) -> str:
    """'YES' or 'NO'. An unclear reply counts as NO (not supported)."""
    found = re.search(r"\b(YES|NO)\b", reply.upper())
    return found.group(1) if found else "NO"


def parse_grade(reply: str) -> str:
    """correct / partly / wrong from a 'VERDICT: X' line, else the last grade word; 'unclear' if none."""
    verdict = re.search(r"VERDICT:\s*(CORRECT|PARTLY|WRONG)", reply.upper())
    if verdict:
        return verdict.group(1).lower()
    found = re.findall(r"\b(CORRECT|PARTLY|WRONG)\b", reply.upper())
    return found[-1].lower() if found else "unclear"


# --- model calls ---------------------------------------------------------------------------------

@dataclass
class Judgement:
    id: str
    type: str
    human: str                      # the human label, or "" if the row has none
    judge: str                      # correct / partly / wrong / refused / unclear
    faithfulness: str               # supported / unsupported / "" for refusals
    unsupported_claims: list[str] = field(default_factory=list)
    question: str = ""

    @property
    def agrees(self) -> bool | None:
        return None if not self.human else self.judge == self.human


def _judge_model_call(chat_fn: ChatFn, system: str, user: str, model: str) -> str:
    return chat_fn(system, user, model=model, num_ctx=config.JUDGE_NUM_CTX)


def judge_row(row: dict[str, str], context: str, model: str, chat_fn: ChatFn = ollama.chat) -> Judgement:
    """Grade one answer row against its retrieved context."""
    base = dict(id=row["id"], type=row["type"], human=row.get("label", ""), question=row["question"])
    if is_refusal(row["app_answer"]):
        return Judgement(**base, judge="refused", faithfulness="")

    unsupported = [
        claim for claim in split_claims(row["app_answer"])
        if parse_yes_no(_judge_model_call(chat_fn, CLAIM_PROMPT, f"Context:\n{context}\n\nClaim: {claim}", model)) == "NO"
    ]
    faithfulness = "unsupported" if unsupported else "supported"

    if row["type"] == UNANSWERABLE:
        grade = "wrong"          # the docs cannot answer it, so any real answer is made up
    else:
        user = (f"Question: {row['question']}\nReference answer: {row['expected_answer']}"
                f"\nAnswer to grade: {row['app_answer']}")
        grade = parse_grade(_judge_model_call(chat_fn, CORRECTNESS_PROMPT, user, model))
    return Judgement(**base, judge=grade, faithfulness=faithfulness, unsupported_claims=unsupported)


def judge_rows(
    rows: Sequence[dict[str, str]],
    retriever: Retriever,
    model: str = config.JUDGE_MODEL,
    chat_fn: ChatFn = ollama.chat,
    progress: Callable[[int, int, Judgement], None] | None = None,
) -> tuple[list[Judgement], int]:
    """Judge all rows. Returns (judgements, number of rows whose retrieved chunks changed since answering)."""
    judgements, stale = [], 0
    for number, row in enumerate(rows, start=1):
        chunks = retriever.retrieve(row["question"])
        if chunk_labels(chunks) != row["chunks_used"]:
            stale += 1               # the index changed since the answers were made
        judgement = judge_row(row, format_context(chunks), model, chat_fn)
        if progress:
            progress(number, len(rows), judgement)
        judgements.append(judgement)
    return judgements, stale


# --- reporting -----------------------------------------------------------------------------------

JUDGEMENT_FIELDS = ["id", "type", "human", "judge", "faithfulness", "agree", "unsupported_claims", "question"]


def to_csv_rows(judgements: Sequence[Judgement]) -> list[dict[str, str]]:
    return [{
        "id": j.id, "type": j.type, "human": j.human, "judge": j.judge, "faithfulness": j.faithfulness,
        "agree": "" if j.agrees is None else ("yes" if j.agrees else "no"),
        "unsupported_claims": " || ".join(c.replace("\n", " ")[:160] for c in j.unsupported_claims),
        "question": j.question,
    } for j in judgements]


def summarize(judgements: Sequence[Judgement], model: str, stale: int = 0) -> str:
    lines = [f"Judge model: {model}"]
    labeled = [j for j in judgements if j.human]

    if labeled:
        needs_model = [j for j in labeled if j.type != UNANSWERABLE and j.judge != "refused"]
        lines += [
            f"Judge agrees with the human labels on {sum(bool(j.agrees) for j in labeled)} of {len(labeled)} rows",
            f"  on the {len(needs_model)} answerable rows the model really had to judge: "
            f"{sum(bool(j.agrees) for j in needs_model)} agree",
            "Disagreements (id: human -> judge): "
            + (", ".join(f"{j.id}: {j.human} -> {j.judge}" for j in labeled if not j.agrees) or "none"),
            "",
            "Faithfulness check on labeled answers that were not refusals:",
        ]
        for name, grades in (("human says correct", {"correct"}), ("human says partly/wrong", {"partly", "wrong"})):
            group = [j for j in labeled if j.human in grades and j.faithfulness]
            flagged = [j.id for j in group if j.faithfulness == "unsupported"]
            lines.append(f"  {name}: {len(flagged)} of {len(group)} flagged unsupported  {flagged}")
        lines.append("Counts (human, judge): " + str(dict(Counter((j.human, j.judge) for j in labeled))))
    else:
        answered = [j for j in judgements if j.judge != "refused"]
        lines += [
            f"No human labels in this file. The judge graded {len(judgements)} answers:",
            "  grades: " + str(dict(Counter(j.judge for j in judgements))),
            f"  faithfulness: {sum(j.faithfulness == 'unsupported' for j in answered)} of {len(answered)} "
            "answered questions have at least one unsupported claim",
        ]
    if stale:
        lines.append(f"\nWarning: {stale} questions retrieved different chunks than when the answers were made.")
    return "\n".join(lines)
