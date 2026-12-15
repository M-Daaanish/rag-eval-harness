"""Settings and file locations. Change a value here, not inside another module.

A few settings can also be set with environment variables, for example:
    JUDGE_MODEL=qwen2.5:7b python -m rag_eval judge
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# --- Ollama (local models) -------------------------------------------------
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "llama3.2")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "qwen2.5:7b")
JUDGE_NUM_CTX = 8192            # tokens the judge reads; Ollama's default can silently cut long input
REQUEST_TIMEOUT_SECONDS = 600

# nomic-embed-text works best when documents and questions start with these prefixes.
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
EMBED_BATCH_SIZE = 32           # chunks sent to Ollama per request

# --- Chunking ---------------------------------------------------------------
CHUNK_WORDS = 250               # most words in one chunk (one long paragraph can go over)
TABLE_ROWS = 8                  # rows of a long table per chunk; the header is repeated

# --- Retrieval --------------------------------------------------------------
TOP_K = 4                       # chunks handed to the answer model
MODES = ("vector", "keyword", "hybrid")
DEFAULT_MODE = "vector"
RETRIEVAL_KS = (3, 5)           # k values reported by the retrieval check
BM25_K1 = 1.5                   # standard BM25 settings
BM25_B = 0.75
RRF_K = 60                      # standard reciprocal rank fusion constant

# --- Corpus -----------------------------------------------------------------
PLAYWRIGHT_REPO = "https://github.com/microsoft/playwright.git"
PLAYWRIGHT_COMMIT = "2b9f878491699cbf85272fa8a36959174c2b4911"


@dataclass(frozen=True)
class Paths:
    """Every file and folder the tool reads or writes, relative to one root folder."""

    root: Path
    docs_src: Path        # the raw Playwright docs (cloned, never modified)
    corpus_dir: Path      # cleaned copies of the docs
    chunks_path: Path
    index_path: Path
    golden_path: Path     # the test cases
    labeled_path: Path    # answers with human labels (the answer key)
    results_dir: Path

    @classmethod
    def from_root(cls, root: Path) -> "Paths":
        root = Path(root)
        docs = os.environ.get("PLAYWRIGHT_DOCS")
        return cls(
            root=root,
            docs_src=Path(docs) if docs else root / "third_party" / "playwright" / "docs" / "src",
            corpus_dir=root / "build" / "corpus",
            chunks_path=root / "build" / "chunks.json",
            index_path=root / "build" / "index.json",
            golden_path=root / "data" / "golden_set.csv",
            labeled_path=root / "data" / "answers_labeled.csv",
            results_dir=root / "results",
        )
