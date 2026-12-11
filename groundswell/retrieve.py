"""The retrieval tool: hybrid search (BM25 + embeddings) over the paper chunks.

Everything here runs locally on the CPU and costs zero Groq tokens.
"""
import asyncio
import re
import time

import faiss
import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from rank_bm25 import BM25Okapi

from groundswell import config
from groundswell.ingest import build_chunks


def words(text: str) -> list[str]:
    """BM25 tokens: lowercase letters and digits only, so "BLEU?" matches "BLEU"."""
    return re.findall(r"[a-z0-9]+", text.lower())


def embed_texts(texts: list[str], embedder, cache, block: int = config.EMBED_BLOCK) -> np.ndarray:
    """Embed the texts, cached in `cache`.

    Embedding a large corpus on a CPU takes minutes, so the work is saved after
    every block of texts: a run that is cut off continues where it stopped, and
    memory use stays flat however large the corpus is.
    """
    if cache.exists():
        vectors = np.load(cache)
        if len(vectors) == len(texts):
            return vectors
        # else: the cache belongs to a different corpus, so it is rebuilt below

    partial = cache.with_suffix(".partial.npy")
    done = np.load(partial) if partial.exists() else None
    start = 0 if done is None else len(done)
    for i in range(start, len(texts), block):
        new = np.array(list(embedder.embed(texts[i:i + block], batch_size=config.EMBED_BATCH)))
        done = new if done is None else np.vstack([done, new])
        np.save(partial, done)
    np.save(cache, done)
    partial.unlink(missing_ok=True)
    return done


class Postings:
    """BM25 as an inverted index: for each word, the chunks that contain it and the word's
    BM25 weight in each. A query adds up a few short lists instead of scanning every chunk
    (rank_bm25's get_scores loops over all chunks per query word).

    Each weight uses rank_bm25's formula with the same operations in the same order, so
    the scores are the same floats, not just the same ranking. Build it after any change
    to the idf or avgdl (shards swap in corpus-wide statistics).
    """

    def __init__(self, bm25: BM25Okapi):
        self.size = bm25.corpus_size
        doc_len = np.array(bm25.doc_len)
        found = {}
        for row, frequencies in enumerate(bm25.doc_freqs):
            for word, count in frequencies.items():
                found.setdefault(word, ([], []))
                found[word][0].append(row)
                found[word][1].append(count)
        self.lists = {}
        for word, (rows, counts) in found.items():
            rows, tf = np.array(rows), np.array(counts)
            idf = bm25.idf.get(word) or 0
            norm = bm25.k1 * (1 - bm25.b + bm25.b * doc_len[rows] / bm25.avgdl)
            self.lists[word] = (rows, idf * (tf * (bm25.k1 + 1) / (tf + norm)))

    def scores(self, query_words: list[str]) -> np.ndarray:
        score = np.zeros(self.size)
        for word in query_words:   # a repeated word counts twice, as in rank_bm25
            if word in self.lists:
                rows, weights = self.lists[word]
                score[rows] += weights
        return score


class Index:
    """BM25 + FAISS index for one chunk size."""

    def __init__(self, size: int, embedder: TextEmbedding, kind: str = config.VECTOR_INDEX):
        self.chunks = build_chunks(size)
        self.bm25 = BM25Okapi([words(c["text"]) for c in self.chunks])
        self.postings = Postings(self.bm25)
        self.vectors = embed_texts([c["text"] for c in self.chunks], embedder,
                                   config.DATA_DIR / f"embeddings_{size}.npy")
        self.faiss = build_faiss(self.vectors, kind)
        self.rows_by_paper = {}
        for row, chunk in enumerate(self.chunks):
            self.rows_by_paper.setdefault(chunk["paper"], []).append(row)

    def vector_top(self, query_vector: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        """The n chunks closest to the query: (row numbers, cosines), best first."""
        scores, rows = self.faiss.search(np.asarray([query_vector], dtype=np.float32), n)
        found = rows[0] >= 0   # FAISS pads with -1 when it finds fewer than n
        return rows[0][found], scores[0][found]


def build_faiss(vectors: np.ndarray, kind: str):
    """Inner product on normalised vectors = cosine. Flat compares the query with every
    vector (exact); HNSW walks a graph of neighbours (approximate, much faster at scale)."""
    if kind == "flat":
        index = faiss.IndexFlatIP(vectors.shape[1])
    elif kind == "hnsw":
        index = faiss.IndexHNSWFlat(vectors.shape[1], config.HNSW_M, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = config.HNSW_EF_SEARCH
    else:
        raise ValueError(f"unknown vector index: {kind}")
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    return index


def fuse(*ranked_lists) -> list[int]:
    """Reciprocal Rank Fusion over each method's top candidates: a chunk both methods
    rank high rises to the top. Rank-based, so its values are never a threshold.
    Ties go to the lower row number, so the order is the same on every run."""
    scores = {}
    for ranked in ranked_lists:
        for position, row in enumerate(ranked, start=1):
            scores[row] = scores.get(row, 0.0) + 1 / (config.RRF_K + position)
    return sorted(scores, key=lambda row: (-scores[row], row))


def rerank_hits(reranker: TextCrossEncoder, question: str, hits: list[dict]) -> None:
    """Score each (question, chunk) pair with the cross-encoder and sort, best first."""
    scores = list(reranker.rerank(question, [h["text"] for h in hits]))
    for hit, score in zip(hits, scores):
        hit["rerank"] = round(float(score), 4)
    hits.sort(key=lambda h: h["rerank"], reverse=True)


class Retriever:
    def __init__(self):
        self.embedder = TextEmbedding(config.EMBED_MODEL)
        self.reranker = TextCrossEncoder(config.RERANK_MODEL)
        self.indexes = {}   # built on first use: most runs touch one chunk size only

    def index_for(self, size: int) -> Index:
        if size not in self.indexes:
            self.indexes[size] = Index(size, self.embedder)
        return self.indexes[size]

    def search(self, question: str, setting: str, method: str = "hybrid", k: int | None = None,
               paper: str | None = None) -> list[dict]:
        """Return the top chunks for a question as 'hits' (chunk + its scores).

        `k` overrides how many are returned. The pipeline never passes it; the
        eval does, to measure retrieval deeper than the answer prompt goes.
        `paper` searches one paper only (the cross-paper router's path).
        """
        if method not in ("bm25", "vector", "hybrid"):
            raise ValueError(f"unknown search method: {method}")
        cfg = config.SETTINGS[setting]
        index = self.index_for(cfg["size"])
        k = k or cfg["k"]
        question_vector = next(iter(self.embedder.query_embed([question])))
        bm25_scores = index.postings.scores(words(question))

        if paper is None:
            bm25_order = np.argsort(-bm25_scores, kind="stable")
            vector_rows, _ = index.vector_top(question_vector, config.FUSION_CANDIDATES)
        else:
            # One paper is a few dozen chunks: score them exactly, no index needed.
            rows = np.array(index.rows_by_paper.get(paper, []), dtype=int)
            if not len(rows):
                return []
            bm25_order = rows[np.argsort(-bm25_scores[rows], kind="stable")]
            vector_rows = rows[np.argsort(-(index.vectors[rows] @ question_vector), kind="stable")]
        bm25_rows = bm25_order[:config.FUSION_CANDIDATES]
        vector_rows = vector_rows[:config.FUSION_CANDIDATES]
        order = {"bm25": list(bm25_rows), "vector": list(vector_rows),
                 "hybrid": fuse(bm25_rows, vector_rows)}[method]

        bm25_rank = {row: position for position, row in enumerate(bm25_order, start=1)}
        hits = [{**index.chunks[row], "bm25_rank": bm25_rank[row],
                 "cosine": round(float(index.vectors[row] @ question_vector), 4), "rerank": None}
                for row in order[: max(cfg["fetch"], k)]]

        if cfg["rerank"]:
            rerank_hits(self.reranker, question, hits)
        return hits[:k]

    @staticmethod
    def top_score(hits: list[dict], setting: str) -> float:
        """The relevance score the decide step compares with its threshold."""
        if not hits:
            return float("-inf")
        if config.SETTINGS[setting]["rerank"]:
            return max(h["rerank"] for h in hits)
        return max(h["cosine"] for h in hits)


def rank_positions(scores: np.ndarray) -> np.ndarray:
    """Position of each chunk when sorted by score, best = 1."""
    positions = np.empty(len(scores), dtype=int)
    positions[np.argsort(-scores)] = np.arange(1, len(scores) + 1)
    return positions


async def search_papers(retriever, question: str, setting: str,
                        timeout_s: float = config.SEARCH_TIMEOUT_S, delay_s: float = 0.0):
    """The pipeline's tool call, over the single index (Retriever) or the shards
    (scatter.ShardedRetriever). Returns (hits, tool_ms, attempts, missing_shards).

    The single index is CPU work, so it runs in a thread and never blocks the event loop.
    A Python thread can't be killed, so a timed-out local search keeps running in the
    background while the retry starts a second one. The sharded search is already async:
    it is awaited directly, and a timeout really cancels its shard calls.
    One retry on timeout; if that also times out, TimeoutError goes to the caller,
    which declines honestly (no keyword-only fallback).
    """
    async def run():
        await asyncio.sleep(delay_s)   # knob to simulate a slow tool
        if isinstance(retriever, Retriever):
            return await asyncio.to_thread(retriever.search, question, setting), []
        return await retriever.search(question, setting)

    started = time.perf_counter()
    for attempt in (1, 2):
        try:
            hits, missing = await asyncio.wait_for(run(), timeout_s)
            return hits, (time.perf_counter() - started) * 1000, attempt, missing
        except TimeoutError:
            if attempt == 2:
                raise
