"""The answer worker's embedder when the embedding service does the embedding (stage 4c).

It has the same `query_embed(texts)` call as fastembed's model, so ShardedRetriever can't
tell the difference. Synchronous on purpose: the retriever already runs the embedder in a
thread (asyncio.to_thread). Each worker then holds no embedding model of its own, and the
service batches queries from every worker together (micro-batching, measured in 4a).
"""
from collections.abc import Iterator

import httpx
import numpy as np

from groundswell import config


class RemoteEmbedder:
    def __init__(self, url: str, timeout_s: float = config.EMBED_CALL_TIMEOUT_S, client: httpx.Client | None = None):
        self.url = url.rstrip("/")
        self.client = client or httpx.Client(timeout=timeout_s)

    def query_embed(self, texts: list[str]) -> Iterator[np.ndarray]:
        for text in texts:
            reply = self.client.post(f"{self.url}/embed", json={"text": text})
            reply.raise_for_status()   # a failed job stays unacknowledged and is retried
            yield np.array(reply.json()["vector"], dtype=np.float32)
