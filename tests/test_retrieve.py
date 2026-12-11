import numpy as np
import pytest

from groundswell import config
from groundswell.retrieve import Index, Postings, Retriever, embed_texts, rank_positions, words


class CountingEmbedder:
    """Stands in for the embedding model: 2-number vectors, and it counts its work."""

    def __init__(self):
        self.embedded = 0

    def embed(self, texts, batch_size=None):
        for text in texts:
            self.embedded += 1
            yield np.array([len(text), 1.0], dtype=np.float32)


TEXTS = ["a", "bb", "ccc", "dddd", "eeeee"]


def test_embeds_every_text_and_caches_the_result(tmp_path):
    cache = tmp_path / "embeddings.npy"
    vectors = embed_texts(TEXTS, CountingEmbedder(), cache, block=2)
    assert vectors.shape == (5, 2)
    assert [v[0] for v in vectors] == [1, 2, 3, 4, 5]
    assert np.array_equal(np.load(cache), vectors)


def test_cached_embeddings_are_reused(tmp_path):
    cache = tmp_path / "embeddings.npy"
    embed_texts(TEXTS, CountingEmbedder(), cache, block=2)
    again = CountingEmbedder()
    embed_texts(TEXTS, again, cache, block=2)
    assert again.embedded == 0


def test_a_run_that_was_cut_off_continues_where_it_stopped(tmp_path):
    cache = tmp_path / "embeddings.npy"
    np.save(tmp_path / "embeddings.partial.npy", np.array([[1, 1.0], [2, 1.0]], dtype=np.float32))
    embedder = CountingEmbedder()
    vectors = embed_texts(TEXTS, embedder, cache, block=2)
    assert embedder.embedded == 3
    assert [v[0] for v in vectors] == [1, 2, 3, 4, 5]
    assert not (tmp_path / "embeddings.partial.npy").exists()


def test_cache_from_a_different_corpus_is_not_trusted(tmp_path):
    cache = tmp_path / "embeddings.npy"
    np.save(cache, np.zeros((3, 2), dtype=np.float32))   # 3 rows, but there are 5 texts
    embedder = CountingEmbedder()
    assert embed_texts(TEXTS, embedder, cache, block=2).shape == (5, 2)
    assert embedder.embedded == 5


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


def test_k_can_be_raised_for_measuring_retrieval(retriever):
    question = "How many identical layers are in the encoder?"
    assert len(retriever.search(question, "A")) == 4
    ten = retriever.search(question, "A", k=10)
    assert len(ten) == 10
    assert [h["id"] for h in ten[:4]] == [h["id"] for h in retriever.search(question, "A")]


def test_vector_method_orders_by_cosine_alone(retriever):
    hits = retriever.search("How many identical layers are in the encoder?", "A", method="vector", k=10)
    cosines = [h["cosine"] for h in hits]
    assert cosines == sorted(cosines, reverse=True)


def test_an_unknown_method_is_refused(retriever):
    with pytest.raises(ValueError):
        retriever.search("anything", "A", method="vectors")


def test_an_index_is_only_built_when_its_chunk_size_is_used(retriever):
    fresh = Retriever()
    assert fresh.indexes == {}
    fresh.search("What is the ratio loss?", "A")
    assert list(fresh.indexes) == [300]


# ---- stage 3: FAISS and top-N fusion ------------------------------------------------
QUESTIONS = ["How many identical layers are in the encoder?", "What is the ratio loss in dynamic chunking?",
             "How does Moshi model the user's speech?"]


def query_vector(retriever, question):
    return next(iter(retriever.embedder.query_embed([question])))


def test_faiss_flat_matches_the_dot_product(retriever):
    index = retriever.index_for(300)
    for question in QUESTIONS:
        qv = query_vector(retriever, question)
        ids, _ = index.vector_top(qv, 10)
        assert list(ids) == list(np.argsort(-(index.vectors @ qv))[:10])


def test_fusion_over_candidates_equals_full_fusion_when_n_is_all(retriever, monkeypatch):
    """With every chunk as a candidate, top-N fusion is the old all-chunk RRF."""
    index = retriever.index_for(300)
    monkeypatch.setattr(config, "FUSION_CANDIDATES", len(index.chunks))
    for question in QUESTIONS:
        qv = query_vector(retriever, question)
        bm25_rank = rank_positions(index.bm25.get_scores(words(question)))
        cosine_rank = rank_positions(index.vectors @ qv)
        reference = 1 / (config.RRF_K + bm25_rank) + 1 / (config.RRF_K + cosine_rank)
        position = {c["id"]: i for i, c in enumerate(index.chunks)}
        hits = retriever.search(question, "A", "hybrid", k=10)
        assert [reference[position[h["id"]]] for h in hits] == sorted(reference, reverse=True)[:10]


def test_hnsw_finds_most_of_the_exact_top_10(retriever):
    flat = retriever.index_for(300)
    hnsw = Index(300, retriever.embedder, kind="hnsw")
    for question in QUESTIONS:
        qv = query_vector(retriever, question)
        exact, _ = flat.vector_top(qv, 10)
        approximate, _ = hnsw.vector_top(qv, 10)
        assert len(set(exact) & set(approximate)) >= 8


def test_a_paper_filter_returns_only_that_paper(retriever):
    hits = retriever.search("How many identical layers are in the encoder?", "A", k=10, paper="HNET")
    assert hits and {h["paper"] for h in hits} == {"HNET"}


def test_an_unknown_paper_returns_nothing(retriever):
    assert retriever.search("anything", "A", paper="NO_SUCH_PAPER") == []


# ---- stage 4a: BM25 as an inverted index ---------------------------------------------
def test_postings_score_exactly_like_rank_bm25(retriever):
    """Same floats, not just the same order: shard parity depends on it."""
    index = retriever.index_for(300)
    postings = Postings(index.bm25)
    for question in QUESTIONS + ["attention attention is all you need", "zzzunknownword the"]:
        assert np.array_equal(postings.scores(words(question)), index.bm25.get_scores(words(question)))
