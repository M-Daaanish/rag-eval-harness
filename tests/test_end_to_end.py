"""Run the real command line against a fake Ollama server, in a temporary repo folder."""
import csv
import shutil
from pathlib import Path

import pytest

from rag_eval import config
from rag_eval.cli import main
from rag_eval.ollama import OllamaError, embed

REAL_DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture()
def repo(tmp_path, sample_docs):
    """A temp repo: cleaned corpus already in place, plus a tiny golden set."""
    (tmp_path / "build").mkdir()
    shutil.copytree(sample_docs, tmp_path / "build" / "corpus")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "golden_set.csv").write_text(
        "id,type,question,expected_answer,source_file,source_section,evidence\n"
        "q1,single,What is the default timeout?,30 seconds.,sample.md,Timeouts,30 seconds by default\n"
        "q2,single,Are failing tests retried?,No.,sample.md,Retries,not retried by default\n"
        "q3,unanswerable,How do I test Electron apps?,not covered,,,\n",
        encoding="utf-8",
    )
    return tmp_path


def run(repo, *args):
    return main(["--root", str(repo), *args])


def test_full_pipeline(repo, fake_ollama, capsys):
    assert run(repo, "chunk") == 0
    assert run(repo, "index") == 0
    assert (repo / "build" / "index.json").exists()

    assert run(repo, "ask", "What is the default timeout?") == 0
    assert "30 seconds" in capsys.readouterr().out

    assert run(repo, "eval-retrieval") == 0
    report = capsys.readouterr().out
    assert "2 answerable questions" in report and "hybrid" in report

    assert run(repo, "answers") == 0
    rows = list(csv.DictReader((repo / "results" / "answers.csv").open(encoding="utf-8")))
    assert [r["id"] for r in rows] == ["q1", "q2", "q3"]
    assert rows[2]["said_dont_know"] == "yes"          # the fake model refuses the Electron question

    assert run(repo, "judge", "--answers", str(repo / "results" / "answers.csv")) == 0
    out = capsys.readouterr().out
    assert "No human labels" in out
    judged = list(csv.DictReader(next((repo / "results").glob("judged_answers_*.csv")).open(encoding="utf-8")))
    assert [r["judge"] for r in judged] == ["correct", "correct", "refused"]


def test_judge_on_the_shipped_labeled_file_reports_agreement(repo, fake_ollama, capsys):
    shutil.copy(REAL_DATA / "answers_labeled.csv", repo / "data" / "answers_labeled.csv")
    shutil.copy(REAL_DATA / "golden_set.csv", repo / "data" / "golden_set.csv")
    assert run(repo, "chunk") == 0 and run(repo, "index") == 0
    assert run(repo, "judge") == 0
    out = capsys.readouterr().out
    assert "agrees with the human labels" in out and "of 40 rows" in out


def test_missing_files_give_a_friendly_error_not_a_traceback(tmp_path, capsys):
    assert run(tmp_path, "chunk") == 1
    assert "Error:" in capsys.readouterr().err


def test_unreachable_ollama_explains_how_to_start_it(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_URL", "http://127.0.0.1:9")      # nothing listens on port 9
    with pytest.raises(OllamaError, match="ollama serve"):
        embed(["x"])


def test_unknown_model_suggests_pulling_it(fake_ollama):
    with pytest.raises(OllamaError, match="HTTP 404"):
        from rag_eval import ollama
        ollama._post("/api/nope", {"model": "ghost"})
