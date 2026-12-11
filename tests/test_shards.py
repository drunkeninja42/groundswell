import numpy as np
import pytest

from groundswell import config
from groundswell.retrieve import Retriever, fuse, words
from groundswell.shards import ShardIndex, build_shards, load_stats, merge_and_fuse, shard_of

QUESTIONS = ["How many identical layers are in the encoder?", "What is the ratio loss in dynamic chunking?",
             "How does Moshi model the user's speech?"]
SHARDS = 2
N = 50


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


@pytest.fixture(scope="module")
def built(retriever, tmp_path_factory):
    folder = build_shards(retriever.index_for(300), SHARDS, tmp_path_factory.mktemp("v1"))
    stats = load_stats(folder)
    return {"folder": folder, "global": [ShardIndex(folder / f"shard{s}", stats) for s in range(SHARDS)],
            "local": [ShardIndex(folder / f"shard{s}", None) for s in range(SHARDS)]}


def ask(retriever, shards, question, paper=None):
    vector = next(iter(retriever.embedder.query_embed([question])))
    return [shard.top(words(question), vector, N, paper) for shard in shards]


def test_placement_is_stable_and_keeps_each_paper_on_one_shard(built):
    assert shard_of("HNET", SHARDS) == shard_of("HNET", SHARDS) == 1   # crc32: the same in every process
    papers = [{c["paper"] for c in shard.chunks} for shard in built["global"]]
    assert papers[0] and papers[1] and not papers[0] & papers[1]


def test_with_global_statistics_a_shard_scores_like_the_single_index(retriever, built):
    index = retriever.index_for(300)
    for question in QUESTIONS:
        single = index.bm25.get_scores(words(question))
        for shard in built["global"]:
            assert np.array_equal(shard.bm25.get_scores(words(question)), single[shard.rows])


def test_with_local_statistics_the_scores_drift(retriever, built):
    index = retriever.index_for(300)
    single = index.bm25.get_scores(words(QUESTIONS[0]))
    shard = built["local"][0]
    assert not np.allclose(shard.bm25.get_scores(words(QUESTIONS[0])), single[shard.rows])


def test_sharded_hybrid_returns_exactly_the_single_index_top_10(retriever, built, monkeypatch):
    monkeypatch.setattr(config, "FUSION_CANDIDATES", N)
    for question in QUESTIONS:
        single = [h["id"] for h in retriever.search(question, "A", "hybrid", k=10)]
        _, _, fused = merge_and_fuse(ask(retriever, built["global"], question), N)
        chunks = retriever.index_for(300).chunks
        assert [chunks[row]["id"] for row in fused[:10]] == single


def test_fusing_on_each_shard_first_gives_a_different_answer(retriever, built):
    """Why the merge works on raw scores: a shard's local ranks are not global ranks."""
    differs = 0
    for question in QUESTIONS:
        replies = ask(retriever, built["global"], question)
        _, _, right = merge_and_fuse(replies, N)
        per_shard = {}
        for reply in replies:
            local = fuse([r[0] for r in reply["bm25"]], [r[0] for r in reply["vector"]])
            for position, row in enumerate(local, start=1):   # each shard's fused order, then a naive merge
                per_shard[row] = position
        wrong = sorted(per_shard, key=lambda row: (per_shard[row], row))
        differs += wrong[:10] != right[:10]
    assert differs >= 1


def test_a_paper_filter_only_finds_that_papers_chunks(retriever, built):
    owner = built["global"][shard_of("HNET", SHARDS)]
    reply = ask(retriever, [owner], QUESTIONS[1], paper="HNET")[0]
    papers = {owner.chunks[owner.position[row]]["paper"] for row, *_ in reply["bm25"] + reply["vector"]}
    assert papers == {"HNET"}
    assert ask(retriever, [owner], QUESTIONS[1], paper="NO_SUCH_PAPER")[0] == {"bm25": [], "vector": []}


def test_every_candidate_carries_its_cosine(retriever, built):
    """Hits found only by BM25 still need a cosine: the refusal threshold reads it."""
    vector = next(iter(retriever.embedder.query_embed([QUESTIONS[0]])))
    shard = built["global"][0]
    for row, _, cosine in shard.top(words(QUESTIONS[0]), vector, N)["bm25"]:
        assert cosine == pytest.approx(float(shard.vectors[shard.position[row]] @ vector), abs=1e-6)
