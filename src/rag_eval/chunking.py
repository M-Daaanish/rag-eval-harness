"""Cut the cleaned docs into chunks: the pieces the chatbot searches.

Each page is split at its headings. A section longer than CHUNK_WORDS is cut again at paragraph
breaks. A long table becomes its own chunks, with the header repeated in each. Every chunk starts
with a label line, "Page title > Section", so the embedding knows where the text came from.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import config
from .models import Chunk

FRONT_MATTER_MARK = "---"


def split_front_matter(text: str) -> tuple[list[str], str]:
    """Split a page into its front matter lines (between the first two '---') and the body."""
    if not text.startswith(FRONT_MATTER_MARK):
        return [], text
    parts = text.split(FRONT_MATTER_MARK, 2)
    if len(parts) < 3:
        return [], text
    return parts[1].split("\n"), parts[2]


def page_title(front_matter: list[str], fallback: str) -> str:
    """The title: "..." line of the front matter, or the fallback (the file name)."""
    for line in front_matter:
        if line.startswith("title:"):
            return line.split(":", 1)[1].strip().strip('"')
    return fallback


def split_sections(text: str) -> list[tuple[str, str]]:
    """Cut a markdown page into (heading, body) pairs at every '#' heading."""
    sections = []
    heading = "Introduction"      # text before the first heading
    body: list[str] = []
    in_code = False              # a '#' inside a code block is a comment, not a heading

    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            in_code = not in_code
        if line.startswith("#") and not in_code:
            sections.append((heading, "\n".join(body)))
            heading = line.lstrip("# ").strip()
            body = []
        else:
            body.append(line)

    sections.append((heading, "\n".join(body)))
    return sections


def is_long_table(paragraph: str, table_rows: int = config.TABLE_ROWS) -> bool:
    lines = paragraph.strip().split("\n")
    return len(lines) > table_rows + 2 and all(line.startswith("|") for line in lines)


def split_table(paragraph: str, table_rows: int = config.TABLE_ROWS) -> list[str]:
    """Cut a long table into pieces of `table_rows` rows; every piece repeats the 2 header lines."""
    lines = paragraph.strip().split("\n")
    header, rows = lines[:2], lines[2:]
    return ["\n".join(header + rows[i:i + table_rows]) for i in range(0, len(rows), table_rows)]


def split_long(body: str, limit: int = config.CHUNK_WORDS, table_rows: int = config.TABLE_ROWS) -> list[str]:
    """Group paragraphs into pieces of at most `limit` words. A long table becomes its own pieces."""
    pieces: list[str] = []
    current: list[str] = []
    count = 0

    def close_current() -> None:
        nonlocal current, count
        if current:
            pieces.append("\n\n".join(current))
        current, count = [], 0

    for paragraph in body.split("\n\n"):
        if is_long_table(paragraph, table_rows):
            close_current()
            pieces.extend(split_table(paragraph, table_rows))
            continue
        words = len(paragraph.split())
        if current and count + words > limit:   # adding it would go over: start a new piece
            close_current()
        current.append(paragraph)
        count += words

    close_current()
    return pieces


def chunk_page(text: str, fallback_title: str, limit: int = config.CHUNK_WORDS) -> list[tuple[str, str]]:
    """Return (section heading, chunk text) pairs for one page."""
    front_matter, body = split_front_matter(text)
    title = page_title(front_matter, fallback_title)
    chunks = []
    for heading, section_body in split_sections(body):
        if not section_body.strip():
            continue
        for piece in split_long(section_body, limit):
            chunks.append((heading, f"{title} > {heading}\n{piece.strip()}"))
    return chunks


def build_chunks(corpus_dir: Path, limit: int = config.CHUNK_WORDS) -> list[Chunk]:
    """Chunk every .md file in corpus_dir (in name order)."""
    corpus_dir = Path(corpus_dir)
    files = sorted(corpus_dir.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No .md files in {corpus_dir}. Run the 'corpus' step first.")
    chunks: list[Chunk] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        for heading, chunk_text in chunk_page(text, path.stem, limit):
            chunks.append({"id": len(chunks), "source_file": path.name, "section": heading, "text": chunk_text})
    return chunks


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(chunks, indent=2), encoding="utf-8")


def load_chunks(path: Path) -> list[Chunk]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the 'chunk' step first.")
    return json.loads(path.read_text(encoding="utf-8"))


def describe(chunks: list[Chunk]) -> str:
    sizes = [len(c["text"].split()) for c in chunks]
    return (f"{len(chunks)} chunks | words per chunk: min {min(sizes)}, "
            f"max {max(sizes)}, average {sum(sizes) // len(sizes)}")
