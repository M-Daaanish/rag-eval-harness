import json

import pytest

from rag_eval import chunking
from rag_eval.chunking import (
    build_chunks, chunk_page, is_long_table, load_chunks, page_title, save_chunks,
    split_front_matter, split_long, split_sections, split_table,
)

TABLE = "\n".join(["| A | B |", "| :- | :- |"] + [f"| row{i} | x |" for i in range(20)])


def test_front_matter_and_title():
    front, body = split_front_matter('---\nid: x\ntitle: "Auto-waiting"\n---\n\nBody')
    assert page_title(front, "fallback") == "Auto-waiting"
    assert body.strip() == "Body"
    assert page_title([], "fallback") == "fallback"
    assert split_front_matter("no front matter") == ([], "no front matter")


def test_sections_split_at_headings_but_not_inside_code_blocks():
    text = "pre\n## One\ntext\n```\n# comment\n```\n## Two\nmore"
    sections = split_sections(text)
    assert [h for h, _ in sections] == ["Introduction", "One", "Two"]
    assert "# comment" in sections[1][1]


def test_long_body_is_grouped_by_paragraph_under_the_limit():
    body = "\n\n".join(["word " * 100] * 5)
    pieces = split_long(body, limit=250)
    assert len(pieces) == 3
    assert all(len(p.split()) <= 250 for p in pieces)


def test_one_huge_paragraph_is_not_cut_in_the_middle():
    assert len(split_long("word " * 400, limit=250)) == 1


def test_long_table_is_cut_into_pieces_with_header_repeated():
    assert is_long_table(TABLE, 8)
    pieces = split_table(TABLE, 8)
    assert len(pieces) == 3
    for piece in pieces:
        assert piece.startswith("| A | B |\n| :- | :- |")
    assert sum(p.count("| row") for p in pieces) == 20


def test_short_table_is_not_cut():
    assert not is_long_table("| A |\n| - |\n| 1 |", 8)


def test_table_becomes_its_own_chunks_not_merged_with_text():
    pieces = split_long("intro paragraph\n\n" + TABLE + "\n\noutro paragraph", limit=250, table_rows=8)
    assert pieces[0] == "intro paragraph"
    assert pieces[-1] == "outro paragraph"
    assert len(pieces) == 5


def test_chunk_text_starts_with_page_title_and_section():
    page = '---\ntitle: "Retries"\n---\n\n## Failures\n\nA test failed.\n'
    assert chunk_page(page, "x") == [("Failures", "Retries > Failures\nA test failed.")]


def test_empty_sections_are_skipped():
    page = "---\ntitle: T\n---\n## Empty\n\n## Full\n\ntext"
    assert [h for h, _ in chunk_page(page, "x")] == ["Full"]


def test_build_chunks_numbers_chunks_in_order(sample_docs):
    chunks = build_chunks(sample_docs)
    assert [c["id"] for c in chunks] == list(range(len(chunks)))
    assert {c["source_file"] for c in chunks} == {"sample.md", "other.md"}
    assert chunks[0]["source_file"] == "other.md"            # files are read in name order
    assert any("# not a heading" in c["text"] for c in chunks)


def test_build_chunks_without_files_explains_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="corpus"):
        build_chunks(tmp_path)


def test_save_and_load_roundtrip(tmp_path, sample_docs):
    chunks = build_chunks(sample_docs)
    save_chunks(chunks, tmp_path / "deep" / "chunks.json")
    assert load_chunks(tmp_path / "deep" / "chunks.json") == chunks
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path / "missing.json")


def test_describe_mentions_count():
    assert chunking.describe([{"id": 0, "source_file": "a", "section": "s", "text": "one two"}]).startswith("1 chunks")
