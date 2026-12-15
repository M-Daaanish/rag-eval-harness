import pytest

from rag_eval.search import KeywordIndex, Retriever, dot, fuse, order_by_score, words

from conftest import fake_embed


def make_index(texts):
    return [{"id": i, "source_file": f"{i}.md", "section": "s", "text": t, "vector": v}
            for i, (t, v) in enumerate(zip(texts, fake_embed(texts)))]


TEXTS = [
    "Node.js: latest 22.x, 24.x or 26.x. Windows 11 macOS 14",
    "Tests are retried by default only when retries are enabled",
    "Locator.fill checks visible enabled editable",
    "The HTML reporter writes the playwright-report folder",
]


def test_words_drops_filler_and_splits_on_dots():
    assert words("What is the Locator.fill timeout?") == ["locator", "fill", "timeout"]


def test_dot_and_order():
    assert dot([1, 2], [3, 4]) == 11
    assert order_by_score([0.1, 0.9, 0.5]) == [1, 2, 0]


def test_fuse_rewards_chunks_that_are_high_in_both_lists():
    assert fuse([[0, 1, 2], [0, 2, 1]])[0] == 0
    # a chunk found by both methods beats a chunk found by one method only
    assert fuse([[5, 1], [1, 9]])[0] == 1
    assert fuse([[0, 1, 2]]) == [0, 1, 2]
    assert fuse([]) == []


def test_keyword_index_finds_exact_rare_words():
    index = KeywordIndex(make_index(TEXTS))
    scores = index.scores("which Node.js versions")
    assert max(range(4), key=lambda i: scores[i]) == 0
    assert KeywordIndex(make_index(TEXTS)).scores("zzzz") == [0.0] * 4


@pytest.mark.parametrize("mode", ["vector", "keyword", "hybrid"])
def test_retrieve_returns_k_chunks_for_every_mode(mode):
    retriever = Retriever(make_index(TEXTS), embed_fn=fake_embed)
    result = retriever.retrieve("Does Locator.fill check editable?", k=2, mode=mode)
    assert len(result) == 2
    assert result[0]["id"] == 2


def test_rank_all_agrees_with_retrieve():
    retriever = Retriever(make_index(TEXTS), embed_fn=fake_embed)
    ranked = retriever.rank_all("retries enabled by default")
    for mode in ("vector", "keyword", "hybrid"):
        assert [c["id"] for c in ranked[mode][:3]] == [c["id"] for c in retriever.retrieve("retries enabled by default", 3, mode)]
        assert len(ranked[mode]) == 4


def test_keyword_mode_does_not_call_the_embedder():
    def boom(texts):
        raise AssertionError("embedder should not be used")
    Retriever(make_index(TEXTS), embed_fn=boom).retrieve("Node.js versions", mode="keyword")


def test_bad_mode_and_empty_index_are_rejected():
    retriever = Retriever(make_index(TEXTS), embed_fn=fake_embed)
    with pytest.raises(ValueError, match="mode"):
        retriever.retrieve("x", mode="magic")
    with pytest.raises(ValueError, match="empty"):
        Retriever([], embed_fn=fake_embed)
