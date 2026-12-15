# rag-eval-harness

A small RAG chatbot that answers questions about the Playwright docs, plus a test setup around it that
measures how good it is. The point of the project is the second half: **how do you test an AI system
when there is no single right output?**

Everything runs locally with [Ollama](https://ollama.com). No API keys, no cost, standard-library Python only.

## How it works

```
Playwright docs ──clean──▶ corpus ──chunk──▶ 333 chunks ──embed──▶ index
                                                                      │
question ──embed──▶ retrieve top-k chunks ◀──────────────────────────┘
                          │
                          ▼
                 llama3.2 answers from those chunks only,
                 or says "I don't know based on the documentation."
```

Three ways to retrieve (`--mode`): `vector` (meaning, via embeddings), `keyword` (BM25, exact words),
`hybrid` (both, merged with reciprocal rank fusion).

## How it is tested

The test cases are the **golden set** (`data/golden_set.csv`): 40 questions, each with the expected answer
and the exact sentence in the docs that contains it. 25 single-page, 8 multi-page, 7 unanswerable (the docs
do not cover them, so the right reply is "I don't know").

| Check | Question it answers | Uses a model? |
|---|---|---|
| Retrieval (`make retrieval`) | Did the right text come back in the top 3 / top 5? | No, plain pass or fail |
| Answers (`make answers`) | What did the chatbot say to all 40 questions? | Yes (the chatbot) |
| Human labels (`data/answers_labeled.csv`) | Is each answer correct, partly, wrong or a refusal? | No, a person |
| Judge (`make judge`) | Can a local model grade answers like the person did? | Yes (the judge) |

Retrieval is checked separately from answers because they fail differently: if the right chunk never
arrives, the model cannot answer correctly however good it is.

## Results

Numbers from the run that produced the labeled answers: v2 chunking, vector retrieval, top-4 chunks,
llama3.2 (3B) for answering and judging.

**Retrieval** (33 answerable questions; a hit means all evidence text is in the top k chunks):

| mode | top-3 | top-5 |
|---|---|---|
| vector | 25 / 33 | 26 / 33 |
| keyword | 24 / 33 | 27 / 33 |
| hybrid | 26 / 33 | 28 / 33 |

With 33 questions, one question is about 3 points, so differences of one or two questions are noise.
No mode is clearly better. Four questions (q11, q16, q32, q35) are missed by every mode at top-5. q11, q16 and
q35 are real vocabulary gaps: the question and the docs use different words ("matched elements" vs "resolves to
exactly one element"). q32 is a strict-rule effect: it needs evidence from two pages, and the chatbot still
answered it correctly from the retries page alone. So the retrieval score is a conservative measure for
multi-page questions.

**Answers** (all 40 labeled; 31 by hand and 9 drafted by Claude against the docs, then approved): 27 correct,
3 partly correct, 3 wrong, 7 refusals (6 correct refusals, 1 false refusal on an answerable question). The chatbot
invented an answer for one of the 7 unanswerable questions. In the first batch of 24 labeled answerable questions,
the right chunk was retrieved for 18 and all 18 were answered correctly; for the other 6 none was. So most wrong
answers are retrieval failures, not model failures.

**Judge** (`make calibrate`, graded against all 40 human labels, which include 9 rows the judge was never tuned on):

| judge model | agrees on all rows | agrees on rows it really had to judge | good answers wrongly flagged | bad answers caught |
|---|---|---|---|---|
| llama3.2 (3B) | 22 / 31 | 14 / 23 | 7 / 17 | 5 / 7 |
| qwen2.5:7b (now the default) | 35 / 40 | 27 / 32 | 2 / 27 | 4 / 6 |

(The 3B row was measured before q08 was relabeled from wrong to correct, on the first 31 labels. The 7B row uses
all 40 current labels. The 7B model scored 25 / 31 and 17 / 23 on the old labels.)

Its mistakes all lean one way: it is too strict. It marks 4 correct answers as "partly" (q03, q04, q07, q21) and
one wrong answer as "partly" (q33). A "correct" verdict from it held up in every case. A "partly" verdict means a
person should look. Caveat: all 9 held-out rows turned out to be correct answers, so they test the judge's
leniency, not its ability to catch bad answers. Catching bad answers is measured on 6 rows only.

## Run it

Requires Python 3.10+, git, and Ollama with two models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
ollama pull qwen2.5:7b      # the judge

make fetch-docs      # once: downloads the docs at a pinned commit
make build           # corpus -> chunks -> index
make retrieval       # retrieval score
make answers         # answer the 40 questions   -> results/answers.csv
make judge           # grade those answers       -> results/judged_*.csv
make calibrate       # check the judge against the human labels
make test            # unit + end-to-end tests, no Ollama needed
```

Ask one question: `PYTHONPATH=src python3 -m rag_eval ask --mode hybrid "How do I run one test file?"`.
Another judge: `PYTHONPATH=src python3 -m rag_eval judge --model llama3.2` (the default judge is `qwen2.5:7b`; run `ollama pull qwen2.5:7b` once, about 5 GB).
Settings (models, URL) can be overridden with `OLLAMA_URL`, `EMBED_MODEL`, `CHAT_MODEL`, `JUDGE_MODEL`.

## Layout

```
src/rag_eval/
  config.py          every setting in one place
  corpus.py          clean the docs (drop non-JavaScript content)
  chunking.py        cut pages into chunks (heading sections, long tables split by rows)
  indexing.py        embed chunks
  search.py          vector, BM25 and hybrid retrieval
  rag.py             build the prompt and answer
  golden.py          golden set and the "evidence found" rule
  retrieval_eval.py  retrieval score
  answers.py         run all questions, pick rows to label
  judge.py           model grader and agreement report
  ollama.py          the only module that talks to Ollama
  cli.py             `python -m rag_eval <command>`
data/                golden set and the human-labeled answers
tests/               50 tests; a fake Ollama server covers the full pipeline
```

## Known limits

- 33 answerable questions is a small sample; see the noise note above.
- The judge prompts were tuned on 31 labels, then checked on 9 new ones, but those 9 were all correct answers (see above), so the check is weak.
- Labels are one person's judgement, and 11 plus the 9 held-out ones were drafted by Claude and approved. q08 was relabeled from wrong to correct.
- The docs are cleaned to JavaScript only, so questions about other languages are out of scope on purpose.

## Licence and attribution

The code in this repo is MIT licensed (see `LICENSE`). The Playwright documentation is Copyright (c) Microsoft
Corporation, licensed under Apache-2.0, and is downloaded, not copied into this repo. See `NOTICE.md`.
