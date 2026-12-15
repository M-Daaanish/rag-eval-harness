"""Three ways to rank chunks for a question.

vector  : meaning. Compare the question's embedding with every chunk's embedding.
keyword : exact words (BM25): rare words that appear in a chunk count the most.
hybrid  : both rankings mixed with reciprocal rank fusion. A chunk scores 1/(RRF_K + rank) in each
          ranking and the scores are added, so a chunk that is high in either list floats up.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable

from . import config, ollama
from .models import IndexedChunk

STOP_WORDS = frozenset(
    "a an the of to in is are do does what which how for on and or it that this be "
    "with as by at when from can i my if there".split()
)

EmbedFn = Callable[[list[str]], list[list[float]]]


def words(text: str) -> list[str]:
    """Lowercase words and numbers without filler words. 'Locator.fill' becomes locator, fill."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP_WORDS]


def dot(a: list[float], b: list[float]) -> float:
    """Multiply two vectors position by position and add it up. Higher means more similar
    (Ollama's vectors are normalised, so this equals cosine similarity)."""
    return sum(x * y for x, y in zip(a, b))


def order_by_score(scores: list[float]) -> list[int]:
    """Positions of the scores, best first."""
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)


def fuse(rankings: list[list[int]], rrf_k: int = config.RRF_K) -> list[int]:
    """Reciprocal rank fusion of several rankings (each a list of positions, best first)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, position in enumerate(ranking, start=1):
            fused[position] = fused.get(position, 0.0) + 1 / (rrf_k + rank)
    return sorted(fused, key=lambda position: fused[position], reverse=True)


class KeywordIndex:
    """BM25 scoring over a list of chunks."""

    def __init__(self, chunks: list[IndexedChunk]):
        self._docs = [Counter(words(c["text"])) for c in chunks]
        self._lengths = [sum(doc.values()) for doc in self._docs]
        self._average_length = sum(self._lengths) / len(self._docs)
        self._doc_freq = Counter(word for doc in self._docs for word in doc)

    def scores(self, query: str) -> list[float]:
        n = len(self._docs)
        result = []
        for doc, length in zip(self._docs, self._lengths):
            score = 0.0
            for word in set(words(query)):
                if word in doc:
                    rarity = math.log(1 + (n - self._doc_freq[word] + 0.5) / (self._doc_freq[word] + 0.5))
                    tf = doc[word]
                    score += rarity * tf * (config.BM25_K1 + 1) / (
                        tf + config.BM25_K1 * (1 - config.BM25_B + config.BM25_B * length / self._average_length)
                    )
            result.append(score)
        return result


class Retriever:
    """Finds the best chunks for a question, using any of the three methods."""

    def __init__(self, index: list[IndexedChunk], embed_fn: EmbedFn = ollama.embed):
        if not index:
            raise ValueError("The index is empty.")
        self.index = index
        self._embed = embed_fn
        self._keywords = KeywordIndex(index)

    def _vector_order(self, question: str) -> list[int]:
        question_vector = self._embed([config.QUERY_PREFIX + question])[0]
        return order_by_score([dot(question_vector, c["vector"]) for c in self.index])

    def _keyword_order(self, question: str) -> list[int]:
        return order_by_score(self._keywords.scores(question))

    def _orders(self, question: str, modes: tuple[str, ...]) -> dict[str, list[int]]:
        orders: dict[str, list[int]] = {}
        if "vector" in modes or "hybrid" in modes:
            orders["vector"] = self._vector_order(question)
        if "keyword" in modes or "hybrid" in modes:
            orders["keyword"] = self._keyword_order(question)
        if "hybrid" in modes:
            orders["hybrid"] = fuse([orders["vector"], orders["keyword"]])
        return orders

    def rank_all(self, question: str) -> dict[str, list[IndexedChunk]]:
        """Every chunk ranked best first, for each method. Embeds the question once."""
        orders = self._orders(question, config.MODES)
        return {mode: [self.index[i] for i in order] for mode, order in orders.items()}

    def retrieve(self, question: str, k: int = config.TOP_K, mode: str = config.DEFAULT_MODE) -> list[IndexedChunk]:
        """The k best chunks for the question."""
        if mode not in config.MODES:
            raise ValueError(f"Unknown mode {mode!r}. Choose one of {config.MODES}.")
        order = self._orders(question, (mode,))[mode]
        return [self.index[i] for i in order[:k]]
