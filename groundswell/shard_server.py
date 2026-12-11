"""One retrieval shard as its own process (stage 4a).

  .venv\\Scripts\\python -m groundswell.shard_server --shard 0 --port 8100
  .venv\\Scripts\\python -m groundswell.shard_server --shard 1 --port 8101 --delay-ms 500 --slow-share 0.2   # sometimes slow

A shard holds no models: the caller embeds the query once and sends the vector,
so a shard is only an index and stays small. Replicas are the same command on
another port.
"""
import argparse
import asyncio
import json
import random

import numpy as np
import uvicorn
from fastapi import FastAPI, Response
from pydantic import BaseModel

from groundswell import config
from groundswell.shards import ShardIndex, load_stats, version_dir


class SearchRequest(BaseModel):
    words: list[str]
    vector: list[float]
    n: int
    paper: str | None = None


def create_app(shard: ShardIndex, delay_ms: float = 0, slow_share: float = 1.0) -> FastAPI:
    app = FastAPI()

    @app.post("/search")
    async def search(request: SearchRequest) -> Response:
        if delay_ms and random.random() < slow_share:
            await asyncio.sleep(delay_ms / 1000)   # knob: a replica that is sometimes slow (GC, noisy neighbour)
        vector = np.asarray(request.vector, dtype=np.float32)
        # Scoring is CPU work: off the event loop, so /health still answers while it runs.
        reply = await asyncio.to_thread(shard.top, request.words, vector, request.n, request.paper)
        # Encoded once with json.dumps: FastAPI's default walks every one of the ~2,000
        # candidate lists through its encoder, which cost more than the search itself.
        return Response(json.dumps(reply), media_type="application/json")

    @app.get("/health")
    async def health() -> dict:
        return {"chunks": len(shard.chunks)}

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--version", type=int, default=config.INDEX_VERSION)
    parser.add_argument("--delay-ms", type=float, default=0)
    parser.add_argument("--slow-share", type=float, default=1.0, help="share of requests that get the delay")
    args = parser.parse_args()
    folder = version_dir(args.version)
    app = create_app(ShardIndex(folder / f"shard{args.shard}", load_stats(folder)), args.delay_ms, args.slow_share)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
