"""The shapes of the data that moves between steps."""
from __future__ import annotations

from typing import TypedDict


class Chunk(TypedDict):
    """One searchable piece of a docs page."""

    id: int
    source_file: str    # for example "test-retries-js.md"
    section: str        # the heading the text sits under
    text: str           # "Page title > Section" on the first line, then the section text


class IndexedChunk(Chunk):
    """A chunk plus its embedding vector."""

    vector: list[float]
