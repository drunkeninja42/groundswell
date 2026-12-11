"""Sharded retrieval (stage 4a): the index split by paper across several shards.

Each shard holds whole papers and answers one question: "what are your best
candidates for this query, with their raw scores?" The caller merges the raw
scores across shards and only then fuses with RRF. Ranks are not comparable
across shards (rank 1 on a small shard is not rank 1 overall), raw scores are,
provided every shard scores BM25 with the same corpus-wide statistics.
"""
import json
import zlib
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from groundswell import config
from groundswell.retrieve import Index, Postings, build_faiss, fuse, words
from groundswell.utils import read_jsonl


def shard_of(paper: str, shards: int) -> int:
    """The shard a paper lives on. crc32, not hash(): Python salts hash() per process,
    so two processes would disagree about where a paper is."""
    return zlib.crc32(paper.encode()) % shards


def version_dir(version: int) -> Path:
    return config.DATA_DIR / "shards" / f"v{version}"


def build_shards(index: Index, shards: int, folder: Path) -> Path:
    """Write one folder per shard (its chunks with their global row number, and their
    vectors) plus the corpus-wide BM25 statistics every shard scores with."""
    for shard in range(shards):
        rows = [row for row, chunk in enumerate(index.chunks) if shard_of(chunk["paper"], shards) == shard]
        out = folder / f"shard{shard}"
        out.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps({"row": row, **index.chunks[row]}, ensure_ascii=False) for row in rows]
        (out / "chunks.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        np.save(out / "vectors.npy", index.vectors[rows])
    stats = {"idf": index.bm25.idf, "avgdl": index.bm25.avgdl, "shards": shards, "chunks": len(index.chunks)}
    (folder / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    return folder


def load_stats(folder: Path) -> dict:
    return json.loads((folder / "stats.json").read_text(encoding="utf-8"))


class ShardIndex:
    """One shard's BM25 + FAISS index. `stats` = the corpus-wide BM25 statistics;
    None keeps the shard's own (only to measure how wrong that would be)."""

    def __init__(self, folder: Path, stats: dict | None):
        self.chunks = read_jsonl(folder / "chunks.jsonl")
        self.rows = np.array([c["row"] for c in self.chunks])   # global row numbers, ascending
        self.position = {int(row): i for i, row in enumerate(self.rows)}
        self.vectors = np.load(folder / "vectors.npy")
        self.bm25 = BM25Okapi([words(c["text"]) for c in self.chunks])
        if stats:
            # BM25 rewards words that are rare in the whole corpus, not just on this shard.
            self.bm25.idf, self.bm25.avgdl = stats["idf"], stats["avgdl"]
        self.postings = Postings(self.bm25)
        self.faiss = build_faiss(self.vectors, config.VECTOR_INDEX)
        self.positions_by_paper = {}
        for i, chunk in enumerate(self.chunks):
            self.positions_by_paper.setdefault(chunk["paper"], []).append(i)

    def top(self, query_words: list[str], query_vector: np.ndarray, n: int, paper: str | None = None) -> dict:
        """This shard's best n candidates per method, with raw scores and global rows:
        {"bm25": [[row, bm25, cosine]], "vector": [[row, cosine]]}."""
        bm25 = self.postings.scores(query_words)
        if paper is None:
            bm25_positions = np.argsort(-bm25, kind="stable")[:n]   # ties: lower row first, as the single index
            cosines, found = self.faiss.search(np.asarray([query_vector], dtype=np.float32), min(n, len(self.chunks)))
            vector_pairs = [[int(self.rows[p]), float(c)] for p, c in zip(found[0], cosines[0]) if p >= 0]
        else:
            positions = np.array(self.positions_by_paper.get(paper, []), dtype=int)
            if not len(positions):
                return {"bm25": [], "vector": []}
            bm25_positions = positions[np.argsort(-bm25[positions], kind="stable")][:n]
            paper_cosines = self.vectors[positions] @ query_vector
            order = np.argsort(-paper_cosines, kind="stable")[:n]
            vector_pairs = [[int(self.rows[positions[i]]), float(paper_cosines[i])] for i in order]
        bm25_cosines = self.vectors[bm25_positions] @ query_vector
        return {"bm25": [[int(self.rows[p]), float(bm25[p]), float(c)] for p, c in zip(bm25_positions, bm25_cosines)],
                "vector": vector_pairs}


def merge(replies: list[dict], method: str, n: int) -> list[list]:
    """The global top n of one method: every shard's candidates by raw score, ties to the
    lower row. Exact, because each shard sent its own top n."""
    candidates = [c for reply in replies for c in reply[method]]
    return sorted(candidates, key=lambda c: (-c[1], c[0]))[:n]


def merge_and_fuse(replies: list[dict], n: int) -> tuple[list[int], list[int], list[int]]:
    """(global BM25 rows, global vector rows, RRF-fused rows), best first."""
    bm25_rows = [c[0] for c in merge(replies, "bm25", n)]
    vector_rows = [c[0] for c in merge(replies, "vector", n)]
    return bm25_rows, vector_rows, fuse(bm25_rows, vector_rows)
