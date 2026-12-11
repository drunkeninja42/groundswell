"""The API worker: stateless, so any number can run behind a load balancer.

  .venv\\Scripts\\python -m groundswell.api --port 8000

POST /ask {question, user_id}, in order:
  1. cache hit                      -> the stored answer at once (no queue, no tokens)
  2. user already has N in flight   -> 429 too_many_in_flight (one user can't fill the queue)
  3. queue full                     -> 503 queue_full + Retry-After (reject now, don't queue forever)
  4. otherwise: put the job on the stream and wait for its reply, up to the deadline
"""
import argparse
import time
import uuid
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from groundswell import config
from groundswell.cache import AnswerCache, IndexVersion
from groundswell.checks import understand
from groundswell.shared_limiter import connect
from groundswell.work_queue import JobQueue

# A user's in-flight requests: a sorted set of request ids scored by start time.
# Old entries are dropped before counting, so a request lost with a dead API worker
# frees its slot after USER_SLOT_TTL_S instead of locking the user out. One script,
# so two requests from the same user can't both see "2 in flight" and both start.
CLAIM_SLOT_SCRIPT = """
local now, ttl = tonumber(ARGV[1]), tonumber(ARGV[2])
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now - ttl)
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[3]) then return 0 end
redis.call('ZADD', KEYS[1], now, ARGV[4])
redis.call('EXPIRE', KEYS[1], ttl)
return 1
"""


class AskRequest(BaseModel):
    question: str
    user_id: str


def user_key(user_id: str) -> str:
    return f"{config.REDIS_PREFIX}user:{user_id}"


def refuse(status: int, error: str) -> JSONResponse:
    return JSONResponse({"error": error, "retry_after_s": config.QUEUE_RETRY_S}, status_code=status,
                        headers={"Retry-After": str(config.QUEUE_RETRY_S)})


def create_api(redis, queue: JobQueue, cache: AnswerCache, versions: IndexVersion,
               setting: str = config.DEFAULT_SETTING) -> FastAPI:
    claim_slot = redis.register_script(CLAIM_SLOT_SCRIPT)

    @asynccontextmanager
    async def lifespan(app):
        await queue.setup()
        yield

    app = FastAPI(lifespan=lifespan)

    @app.post("/ask")
    async def ask(request: AskRequest):
        request_id = uuid.uuid4().hex
        cached = await cache.get(request.question, setting, await versions.current())
        if cached:
            return {**cached, "request_id": request_id, "cache": True}

        slots = user_key(request.user_id)
        if not await claim_slot(keys=[slots], args=[time.time(), config.USER_SLOT_TTL_S,
                                                    config.USER_MAX_IN_FLIGHT, request_id]):
            return refuse(429, "too_many_in_flight")
        try:
            job = {"request_id": request_id, "question": request.question,
                   "user_id": request.user_id, "arrived": time.time()}
            if not await queue.submit(job):
                return refuse(503, "queue_full")
            # Wait as long as the person's deadline (plus a little for the hand-over);
            # the answer worker's own deadline already counts the time spent queued.
            wait_s = config.DEADLINE_S[understand(request.question)] + config.REPLY_GRACE_S
            row = await queue.wait_result(request_id, wait_s)
        finally:
            await redis.zrem(slots, request_id)
        if row is None:
            return JSONResponse({"error": "no_reply_in_time", "request_id": request_id}, status_code=504)
        return row

    @app.get("/health")
    async def health() -> dict:
        return {"queue_depth": await queue.depth(), "index_version": await versions.current()}

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    redis = connect()
    app = create_api(redis, JobQueue(redis), AnswerCache(redis), IndexVersion(redis))
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
