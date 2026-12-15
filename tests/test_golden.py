from rag_eval.golden import GoldenQuestion, evidence_found, load_golden

ROW = {
    "id": "q32", "type": "multi", "question": "Q?", "expected_answer": "A.",
    "source_file": "test-parallel-js.md; test-retries-js.md",
    "evidence": "Workers are always shutdown after a || A new worker process starts with the retry",
}


def chunk(source, text):
    return {"id": 0, "source_file": source, "section": "s", "text": text}


def test_from_row_splits_files_and_evidence():
    q = GoldenQuestion.from_row(ROW)
    assert q.source_files == ("test-parallel-js.md", "test-retries-js.md")
    assert q.evidence == ("Workers are always shutdown after a", "A new worker process starts with the retry")
    assert q.answerable


def test_unanswerable_row_has_no_evidence():
    q = GoldenQuestion.from_row({**ROW, "type": "unanswerable", "source_file": "", "evidence": ""})
    assert not q.answerable and q.evidence == () and q.source_files == ()


def test_every_evidence_excerpt_must_be_found():
    q = GoldenQuestion.from_row(ROW)
    first = chunk("test-parallel-js.md", "Workers are always shutdown after a test failure")
    second = chunk("test-retries-js.md", "A new worker process starts with the retry")
    assert evidence_found(q, [first, second])
    assert not evidence_found(q, [first])


def test_strict_rule_ignores_other_files_but_default_accepts_them():
    q = GoldenQuestion.from_row({**ROW, "source_file": "ci.md", "evidence": "npx playwright install"})
    elsewhere = chunk("intro-js.md", "run npx playwright install --with-deps")
    assert evidence_found(q, [elsewhere])
    assert not evidence_found(q, [elsewhere], strict=True)


def test_shipped_golden_set_is_well_formed(tmp_path):
    from pathlib import Path
    questions = load_golden(Path(__file__).resolve().parents[1] / "data" / "golden_set.csv")
    assert len(questions) == 40
    assert len({q.id for q in questions}) == 40
    assert sum(q.type == "unanswerable" for q in questions) == 7
    assert all(q.evidence and q.source_files for q in questions if q.answerable)
