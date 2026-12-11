"""An answer worker: takes jobs from the Redis Stream and answers them with the Relay.

  .venv\\Scripts\\python -m groundswell.answer_worker --name w1 --shards "http://127.0.0.1:8100;http://127.0.0.1:8101"

`--shards`: one entry per shard separated by ";", replicas of a shard separated by ",".
Each process runs `concurrency` loops: answering is mostly waiting on the model and
the shards, so one process keeps several jobs going at once.

Every job reads the index version first and uses the Relay for that version, so a
flip moves new jobs to the new shards while jobs already running finish on the old.
"""
import argparse
import asyncio
import logging
import time

import httpx
from fastembed.rerank.cross_encoder import TextCrossEncoder

from groundswell import config
from groundswell.breaker import CircuitBreaker
from groundswell.cache import AnswerCache, IndexVersion
from groundswell.remote_embed import RemoteEmbedder
from groundswell.retrieve import Retriever
from groundswell.scatter import ShardedRetriever, load_chunk_store
from groundswell.service import MODELS, Relay
from groundswell.shards import version_dir
from groundswell.shared_limiter import RedisModelLimiter, connect
from groundswell.work_queue import JobQueue

log = logging.getLogger(__name__)


class AnswerWorker:
    def __init__(self, queue: JobQueue, relay_for_version, cache: AnswerCache, versions: IndexVersion,
                 name: str, concurrency: int = config.WORKER_CONCURRENCY,
                 block_ms: int = config.WORKER_BLOCK_MS, clock=time.time):
        self.queue = queue
        self.relay_for_version = relay_for_version   # async: version -> Relay
        self.cache = cache
        self.versions = versions
        self.name = name
        self.concurrency = concurrency
        self.block_ms = block_ms
        self.clock = clock

    async def run(self, stop: asyncio.Event):
        await asyncio.gather(*(self.serve(f"{self.name}-{i}", stop) for i in range(self.concurrency)))

    async def serve(self, consumer: str, stop: asyncio.Event):
        while not stop.is_set():
            taken = await self.queue.next_job(consumer, self.block_ms)
            if taken is None:
                continue
            entry_id, job = taken
            try:
                await self.answer(entry_id, job)
            except Exception:   # the one broad catch: a bad job must not stop the loop serving the rest
                # Left unacknowledged on purpose: it is retried, and given up after MAX_DELIVERIES.
                log.exception("job %s failed", job["request_id"])

    async def answer(self, entry_id: str, job: dict):
        version = await self.versions.current()
        relay = await self.relay_for_version(version)
        row = await relay.handle(job["question"], request_id=job["request_id"], user_id=job["user_id"],
                                 queued_s=max(0.0, self.clock() - job["arrived"]))
        if row["status"] == "ok" and (row.get("outcome") or "").startswith("answered"):
            # Under the version that answered it, even if the index flipped meanwhile.
            await self.cache.put(job["question"], relay.setting, version, row)
        await self.queue.finish(entry_id, job["request_id"], row)


def load_models(embed_url: str | None) -> tuple:
    """(embedder, reranker). With the embedding service, the worker loads only the reranker."""
    if embed_url:
        return RemoteEmbedder(embed_url), TextCrossEncoder(config.RERANK_MODEL)
    models = Retriever()
    return models.embedder, models.reranker


def parse_shards(text: str) -> list[list[str]]:
    return [shard.split(",") for shard in text.split(";")]


async def serve_forever(args):
    redis = connect()
    queue, cache, versions = JobQueue(redis), AnswerCache(redis), IndexVersion(redis)
    await queue.setup()
    client = httpx.AsyncClient(timeout=None)   # every call has its own deadline already
    embedder, reranker = load_models(args.embed_url)
    limiters = {model: RedisModelLimiter(redis, model) for model in MODELS}
    breaker = CircuitBreaker()                 # one per process, shared by every version's Relay
    source = "real" if "groq" in config.BASE_URL else "stand-in"
    relays = {}

    async def relay_for_version(version: int) -> Relay:
        if version not in relays:
            replicas = await versions.replicas(version) or parse_shards(args.shards)
            retriever = ShardedRetriever(replicas, load_chunk_store(version_dir(version)), embedder, reranker,
                                         client)
            relays[version] = Relay(retriever, client, scenario="service", source=source,
                                    run_name=f"service_{args.name}_v{version}", engine="graph",
                                    limiters=limiters, breaker=breaker, index_version=version)
        return relays[version]

    worker = AnswerWorker(queue, relay_for_version, cache, versions, args.name, args.concurrency)
    await worker.run(asyncio.Event())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--shards", required=True, help='"a0,a1;b0,b1": shards by ";", replicas by ","')
    parser.add_argument("--concurrency", type=int, default=config.WORKER_CONCURRENCY)
    parser.add_argument("--embed-url", help="the embedding service; default: embed in this process")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    asyncio.run(serve_forever(args))


if __name__ == "__main__":
    main()
