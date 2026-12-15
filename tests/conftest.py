"""Shared test helpers: a deterministic fake embedder and a fake Ollama server."""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from rag_eval import config


def fake_embed(texts: list[str]) -> list[list[float]]:
    """A bag-of-words hash vector. Not smart, but deterministic and good enough for plumbing tests."""
    vectors = []
    for text in texts:
        vector = [0.0] * 64
        for word in re.findall(r"\w+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        vectors.append([x / norm for x in vector])
    return vectors


def fake_chat_reply(system: str, user: str) -> str:
    """What the fake model says: refuses 'unknown' topics, passes judge checks, answers otherwise."""
    if "You check one claim" in system:
        return "YES"
    if "You grade an answer" in system:
        return "Key fact present.\nVERDICT: CORRECT"
    question = user.rsplit("Question:", 1)[-1]          # look at the question only, not the context
    if "electron" in question.lower():
        return config_refusal()
    return "The default timeout is 30 seconds."


def config_refusal() -> str:
    from rag_eval.rag import REFUSAL
    return REFUSAL


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:          # noqa: N802 (name set by the http.server API)
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/embed":
            body = {"embeddings": fake_embed(payload["input"])}
        elif self.path == "/api/chat":
            system, user = (m["content"] for m in payload["messages"])
            body = {"message": {"content": fake_chat_reply(system, user)}}
        else:
            self.send_error(404, "unknown path")
            return
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:   # keep test output quiet
        pass


@pytest.fixture()
def fake_ollama(monkeypatch):
    """Start a fake Ollama server on a free port and point the client at it."""
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(config, "OLLAMA_URL", f"http://127.0.0.1:{server.server_port}")
    yield server
    server.shutdown()
    server.server_close()


SAMPLE_PAGE = """---
id: sample
title: "Sample page"
---

Intro text before any heading.

## Timeouts

The default timeout is 30 seconds by default.

```bash
# not a heading
npx playwright test
```

## Retries

Failing tests are not retried by default.
"""


@pytest.fixture()
def sample_docs(tmp_path):
    """A tiny docs folder with two pages in the cleaned-corpus shape."""
    folder = tmp_path / "corpus"
    folder.mkdir()
    (folder / "sample.md").write_text(SAMPLE_PAGE, encoding="utf-8")
    (folder / "other.md").write_text("---\ntitle: \"Other\"\n---\n\n## Electron\n\nNothing here.\n", encoding="utf-8")
    return folder
