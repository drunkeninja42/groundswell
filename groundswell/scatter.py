"""Scatter-gather over the retrieval shards (stage 4a).

The answer side embeds the question once, asks every shard in parallel for its
best candidates, merges their raw scores into global lists, fuses them, and
fetches the winners' text from the chunk store: the index returns ids, a
document store returns content. A shard that fails or misses the deadline is
left out, and the caller is told which: a partial answer beats no answer.
"""
import asyncio
from pathlib import Path

import httpx

from groundswell import config
from groundswell.retrieve import rerank_hits, words
from groundswell.shards import merge_and_fuse, shard_of
from groundswell.utils import read_jsonl


def load_chunk_store(folder: Path) -> dict[int, dict]:
    """Every chunk by global row, read from the shard folders."""
    store = {}
    for shard_folder in sorted(folder.glob("shard*")):
        for chunk in read_jsonl(shard_folder / "chunks.jsonl"):
            row = chunk.pop("row")
            store[row] = chunk
    return store


class ShardedRetriever:
    """The same search as Retriever, answered by shards over HTTP.
    `replicas[s]` = the base URLs serving shard s."""

    def __init__(self, replicas: list[list[str]], chunks: dict[int, dict], embedder, reranker,
                 client: httpx.AsyncClient, deadline_s: float = config.SEARCH_TIMEOUT_S,
                 hedge_after_s: float = config.HEDGE_AFTER_MS / 1000):
        self.replicas = replicas
        self.chunks = chunks
        self.embedder = embedder
        self.reranker = reranker
        self.client = client
        self.deadline_s = deadline_s
        self.hedge_after_s = hedge_after_s
        self.in_flight = {url: 0 for urls in replicas for url in urls}
        self.calls = 0    # shard calls asked for (one per shard per search)
        self.hedges = 0   # extra requests sent by hedging: the price of a shorter tail

    async def call(self, url: str, body: dict) -> dict | None:
        """One request to one replica; None if it failed. The caller already counted it in flight."""
        try:
            response = await self.client.post(f"{url}/search", json=body)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError:
            return None
        finally:
            self.in_flight[url] -= 1

    async def ask_shard(self, shard: int, body: dict) -> dict | None:
        """One shard's candidates, or None if every replica failed or the deadline passed.

        Start on the replica with the fewest requests in flight. If it has not answered
        after `hedge_after_s` (about the p95 of a shard call), send the same request to
        another replica and take whichever answers first: the slow tail of one replica
        stops being the tail of every query. A replica that fails is replaced at once.
        """
        self.calls += 1
        untried = list(self.replicas[shard])
        running = set()

        def may_hedge() -> bool:
            # A budget, because hedges add load: without one, a slow system hedges more,
            # which makes it slower, which makes it hedge more.
            return bool(untried) and self.hedges < config.HEDGE_BUDGET * self.calls

        def launch():
            url = min(untried, key=lambda u: self.in_flight[u])
            untried.remove(url)
            self.in_flight[url] += 1   # counted now, so a search starting next sees it
            running.add(asyncio.create_task(self.call(url, body)))

        try:
            async with asyncio.timeout(self.deadline_s):
                launch()
                while running:
                    hedge = self.hedge_after_s if may_hedge() else None
                    done, running = await asyncio.wait(running, timeout=hedge, return_when=asyncio.FIRST_COMPLETED)
                    if not done:
                        self.hedges += 1
                        launch()   # too slow: hedge
                        continue
                    for task in done:
                        if task.result() is not None:
                            return task.result()
                    if untried:
                        launch()   # it failed: fail over
                return None
        except TimeoutError:
            return None
        finally:
            for task in running:
                task.cancel()   # the loser of a hedge, or anything left at the deadline
            await asyncio.gather(*running, return_exceptions=True)

    async def scatter(self, body: dict, targets: list[int]) -> tuple[list[dict], list[int]]:
        """Ask the target shards in parallel: (replies that came back, shards that did not)."""
        replies = await asyncio.gather(*(self.ask_shard(s, body) for s in targets))
        return [r for r in replies if r is not None], [s for s, r in zip(targets, replies) if r is None]

    async def search(self, question: str, setting: str, method: str = "hybrid", k: int | None = None,
                     paper: str | None = None) -> tuple[list[dict], list[int]]:
        """(hits, shards that did not answer). Hits match Retriever.search."""
        cfg = config.SETTINGS[setting]
        k = k or cfg["k"]
        vector = await asyncio.to_thread(lambda: next(iter(self.embedder.query_embed([question]))))
        # A paper lives on exactly one shard, so a filtered search asks only that shard.
        targets = list(range(len(self.replicas))) if paper is None else [shard_of(paper, len(self.replicas))]
        body = {"words": words(question), "vector": vector.tolist(), "n": config.FUSION_CANDIDATES, "paper": paper}
        answered, missing = await self.scatter(body, targets)

        bm25_rows, vector_rows, fused = merge_and_fuse(answered, config.FUSION_CANDIDATES)
        order = {"bm25": bm25_rows, "vector": vector_rows, "hybrid": fused}[method]
        cosine = {c[0]: c[-1] for reply in answered for c in reply["bm25"] + reply["vector"]}
        # A rank past the candidate list is unknown here: no shard sent it.
        bm25_rank = {row: position for position, row in enumerate(bm25_rows, start=1)}
        hits = [{**self.chunks[row], "bm25_rank": bm25_rank.get(row), "cosine": round(cosine[row], 4),
                 "rerank": None} for row in order[: max(cfg["fetch"], k)]]
        if cfg["rerank"]:
            await asyncio.to_thread(rerank_hits, self.reranker, question, hits)
        return hits[:k], missing
