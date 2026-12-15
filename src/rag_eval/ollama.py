"""A tiny client for a local Ollama server. Standard library only."""
from __future__ import annotations

import json
import urllib.error
import urllib.request

from . import config


class OllamaError(RuntimeError):
    """Ollama is unreachable or rejected a request. The message says how to fix it."""


def _post(path: str, payload: dict) -> dict:
    url = config.OLLAMA_URL.rstrip("/") + path
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=config.REQUEST_TIMEOUT_SECONDS) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:       # must come before URLError (it is a subclass)
        detail = error.read().decode("utf-8", errors="replace").strip()
        hint = f" Try: ollama pull {payload.get('model', '<model>')}" if error.code == 404 else ""
        raise OllamaError(f"Ollama returned HTTP {error.code} for {path}: {detail}.{hint}") from error
    except urllib.error.URLError as error:
        raise OllamaError(
            f"Cannot reach Ollama at {config.OLLAMA_URL}. "
            "Is it running? Open the Ollama app or run 'ollama serve'."
        ) from error


def embed(texts: list[str], model: str | None = None) -> list[list[float]]:
    """Turn texts into vectors (one list of numbers per text)."""
    reply = _post("/api/embed", {"model": model or config.EMBED_MODEL, "input": texts})
    return reply["embeddings"]


def chat(
    system: str,
    user: str,
    *,
    model: str | None = None,
    temperature: float = 0.0,
    num_ctx: int | None = None,
) -> str:
    """Ask a chat model one question and return its reply as text."""
    options: dict = {"temperature": temperature}
    if num_ctx:
        options["num_ctx"] = num_ctx
    reply = _post("/api/chat", {
        "model": model or config.CHAT_MODEL,
        "stream": False,
        "options": options,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    })
    return reply["message"]["content"]
