"""Turn every chunk into a vector (an embedding) and save the result as the search index."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from . import config, ollama
from .models import Chunk, IndexedChunk

EmbedFn = Callable[[list[str]], list[list[float]]]


def build_index(
    chunks: list[Chunk],
    embed_fn: EmbedFn = ollama.embed,
    batch_size: int = config.EMBED_BATCH_SIZE,
    progress: Callable[[int, int], None] | None = None,
) -> list[IndexedChunk]:
    """Embed all chunks (in batches) and return them with a 'vector' field added."""
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        vectors.extend(embed_fn([config.DOCUMENT_PREFIX + c["text"] for c in batch]))
        if progress:
            progress(len(vectors), len(chunks))
    return [{**chunk, "vector": vector} for chunk, vector in zip(chunks, vectors)]


def save_index(index: list[IndexedChunk], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index), encoding="utf-8")


def load_index(path: Path) -> list[IndexedChunk]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the 'index' step first (needs Ollama running).")
    return json.loads(path.read_text(encoding="utf-8"))
