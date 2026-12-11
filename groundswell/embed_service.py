"""The embedding service with micro-batching (stage 4a).

  .venv\\Scripts\\python -m groundswell.embed_service --port 8200

A model call has a fixed cost (setup, Python overhead, one pass through the
network) plus a small cost per text, so embedding 16 queries at once costs far
less than 16 single calls. The batcher holds each query for at most
max_wait_ms, or until max_batch queries are waiting, then embeds them together.
The trade: a little added latency per query for much more throughput.
"""
import argparse
import asyncio

import numpy as np
import uvicorn
from fastapi import FastAPI
from fastembed import TextEmbedding
from pydantic import BaseModel

from groundswell import config
from groundswell.utils import fine_timer


class MicroBatcher:
    """`embed_batch(texts) -> array of vectors` is the model call; it runs in a thread
    so the event loop keeps collecting the next batch while this one is embedded."""

    def __init__(self, embed_batch, max_batch: int = config.EMBED_MAX_BATCH,
                 max_wait_ms: float = config.EMBED_MAX_WAIT_MS):
        self.embed_batch = embed_batch
        self.max_batch = max_batch
        self.max_wait_s = max_wait_ms / 1000
        self.waiting = None   # (text, future) pairs; made inside the running event loop
        self.worker = None
        self.batch_sizes = []   # one entry per model call, for the measurements

    async def embed(self, text: str) -> np.ndarray:
        if self.worker is None:
            self.waiting = asyncio.Queue()
            self.worker = asyncio.create_task(self.run())
        future = asyncio.get_running_loop().create_future()
        await self.waiting.put((text, future))
        return await future

    async def run(self):
        """One batch at a time: while the model works, new queries queue up and form
        the next batch, so under load batches fill without waiting at all."""
        while True:
            batch = [await self.waiting.get()]
            try:
                async with asyncio.timeout(self.max_wait_s):
                    while len(batch) < self.max_batch:
                        batch.append(await self.waiting.get())
            except TimeoutError:
                pass   # waited long enough: send what we have
            await self.embed_and_answer(batch)

    async def embed_and_answer(self, batch: list):
        batch = [(text, future) for text, future in batch if not future.cancelled()]   # callers who gave up
        if not batch:
            return
        self.batch_sizes.append(len(batch))
        try:
            vectors = await asyncio.to_thread(self.embed_batch, [text for text, _ in batch])
        except Exception as error:   # any model error belongs to every caller in the batch, not to the worker
            for _, future in batch:
                if not future.done():
                    future.set_exception(error)
            return
        for (_, future), vector in zip(batch, vectors):
            if not future.done():
                future.set_result(vector)


def query_model() -> callable:
    """The real model call: bge query embeddings (they add bge's query instruction)."""
    model = TextEmbedding(config.EMBED_MODEL)
    return lambda texts: np.array(list(model.query_embed(texts)))


class EmbedRequest(BaseModel):
    text: str


def create_app(batcher: MicroBatcher) -> FastAPI:
    app = FastAPI()

    @app.post("/embed")
    async def embed(request: EmbedRequest) -> dict:
        return {"vector": (await batcher.embed(request.text)).tolist()}

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--max-batch", type=int, default=config.EMBED_MAX_BATCH)
    parser.add_argument("--max-wait-ms", type=float, default=config.EMBED_MAX_WAIT_MS)
    args = parser.parse_args()
    fine_timer()   # a 5 ms window must be 5 ms, not Windows' default 15.6 ms tick
    app = create_app(MicroBatcher(query_model(), args.max_batch, args.max_wait_ms))
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
