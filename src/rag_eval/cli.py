"""Command line entry point:  python -m rag_eval <command>   (or 'make <target>').

Commands, in the order you normally run them:
  corpus          clean the Playwright docs into build/corpus
  chunk           cut the corpus into build/chunks.json
  index           embed the chunks into build/index.json (needs Ollama)
  ask "..."       ask the chatbot one question (needs Ollama)
  eval-retrieval  score retrieval on the golden set (needs Ollama)
  answers         answer every golden question into results/answers.csv (needs Ollama)
  judge           grade answers with a local model (needs Ollama)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import answers as answers_mod
from . import chunking, config, corpus, indexing, judge as judge_mod, retrieval_eval
from .golden import load_golden
from .ollama import OllamaError
from .rag import answer, chunk_labels
from .search import Retriever
from .tabular import read_csv, write_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag_eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=config.REPO_ROOT, help="repo folder (default: this repo)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("corpus", help="clean the Playwright docs")
    sub.add_parser("chunk", help="cut the corpus into chunks")
    sub.add_parser("index", help="embed the chunks")

    ask = sub.add_parser("ask", help="ask one question")
    ask.add_argument("question", nargs="+")
    ask.add_argument("--mode", choices=config.MODES, default=config.DEFAULT_MODE)
    ask.add_argument("-k", type=int, default=config.TOP_K)

    sub.add_parser("eval-retrieval", help="score retrieval on the golden set")

    answers = sub.add_parser("answers", help="answer every golden question")
    answers.add_argument("--mode", choices=config.MODES, default=config.DEFAULT_MODE)
    answers.add_argument("-k", type=int, default=config.TOP_K)

    judge = sub.add_parser("judge", help="grade answers with a local model")
    judge.add_argument("--answers", type=Path, default=None,
                       help="answers CSV (default: data/answers_labeled.csv, which has human labels)")
    judge.add_argument("--model", default=config.JUDGE_MODEL, help="Ollama model that grades")
    return parser


def _progress(prefix: str):
    def show(done: int, total: int, extra: str = "") -> None:
        print(f"{prefix} {done}/{total} {extra}".rstrip())
    return show


def run(args: argparse.Namespace) -> int:
    paths = config.Paths.from_root(args.root)

    if args.command == "corpus":
        for report in corpus.build_corpus(paths.docs_src, paths.corpus_dir):
            for heading in report.dropped_sections:
                print(f"  dropped section: {heading}")
            print(f"{report.name}: {report.words_before} -> {report.words_after} words")
        return 0

    if args.command == "chunk":
        chunks = chunking.build_chunks(paths.corpus_dir)
        chunking.save_chunks(chunks, paths.chunks_path)
        print(chunking.describe(chunks))
        return 0

    if args.command == "index":
        chunks = chunking.load_chunks(paths.chunks_path)
        index = indexing.build_index(chunks, progress=lambda done, total: print(f"embedded {done} / {total}"))
        indexing.save_index(index, paths.index_path)
        print(f"saved {paths.index_path}")
        return 0

    retriever = Retriever(indexing.load_index(paths.index_path))

    if args.command == "ask":
        result = answer(" ".join(args.question), retriever, k=args.k, mode=args.mode)
        print(result.text)
        print("\nChunks used:")
        for line in chunk_labels(result.chunks).split("; "):
            print(" -", line)
        return 0

    questions = load_golden(paths.golden_path)

    if args.command == "eval-retrieval":
        total, results = retrieval_eval.evaluate(retriever, questions)
        print(retrieval_eval.format_report(total, results))
        return 0

    if args.command == "answers":
        rows = answers_mod.run_answers(questions, retriever, k=args.k, mode=args.mode, progress=_progress("answered"))
        out = paths.results_dir / "answers.csv"
        answers_mod.save_answers(rows, out)
        print(f"\nSaved {len(rows)} answers to {out}")
        print("Rows with to_label = yes are the ones worth labeling by hand.")
        return 0

    if args.command == "judge":
        source = args.answers or paths.labeled_path
        rows = read_csv(source)
        judgements, stale = judge_mod.judge_rows(
            rows, retriever, model=args.model,
            progress=lambda n, total, j: print(f"{n}/{total} {j.id}: judge={j.judge} faithfulness={j.faithfulness or '-'} human={j.human or '-'}"),
        )
        safe_model = args.model.replace(":", "_").replace("/", "_")
        out = paths.results_dir / f"judged_{Path(source).stem}_{safe_model}.csv"
        write_csv(out, judge_mod.to_csv_rows(judgements), judge_mod.JUDGEMENT_FIELDS)
        print("\n" + judge_mod.summarize(judgements, args.model, stale))
        print(f"\nSaved {out}")
        return 0

    raise AssertionError(f"unhandled command {args.command}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (OllamaError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
