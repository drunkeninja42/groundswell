"""The work queue between API workers and answer workers: a Redis Stream.

  API worker     submit(job)            XADD, refused when the queue is full
  answer worker  next_job(me)           XREADGROUP: each job goes to one worker of the group
                 finish(entry, row)     store the reply once, then XACK + XDEL
  API worker     wait_result(request)   BLPOP on the request's own list

At-least-once: a job stays "pending" under the worker that read it until that worker
acknowledges it. If the worker dies, the job sits idle; after claim_idle_ms another
worker takes it over (XAUTOCLAIM) and runs it again. So a job can run twice, and
finish() makes the second run harmless: the reply is stored with SET NX, and only
the run that stored it pushes it to the waiting API worker.

A job that kills every worker that takes it (a poison message) would bounce forever;
after max_deliveries it is answered with an error and removed.
"""
import json

from groundswell import config

STREAM = f"{config.REDIS_PREFIX}jobs"
GROUP = "answerers"
POISON_REPLY = ("Something went wrong while answering this question, and trying again "
                "failed too. Please try again later or rephrase it.")

# Store the reply once and hand it over, and remove the job, all in one step:
# a crash between "stored" and "pushed" would leave the API worker waiting for nothing.
# KEYS: result, done list, stream. ARGV: reply, ttl, group, entry id.
FINISH_SCRIPT = """
local delivered = 0
if redis.call('SET', KEYS[1], ARGV[1], 'NX', 'EX', ARGV[2]) then
  redis.call('LPUSH', KEYS[2], ARGV[1])
  redis.call('EXPIRE', KEYS[2], ARGV[2])
  delivered = 1
end
redis.call('XACK', KEYS[3], ARGV[3], ARGV[4])
redis.call('XDEL', KEYS[3], ARGV[4])
return delivered
"""


def done_key(request_id: str) -> str:
    return f"{config.REDIS_PREFIX}done:{request_id}"


class JobQueue:
    def __init__(self, redis, limit: int = config.QUEUE_LIMIT, claim_idle_ms: int = config.CLAIM_IDLE_MS,
                 max_deliveries: int = config.MAX_DELIVERIES):
        self.redis = redis
        self.limit = limit
        self.claim_idle_ms = claim_idle_ms
        self.max_deliveries = max_deliveries
        self.finish_script = redis.register_script(FINISH_SCRIPT)

    async def setup(self):
        groups = await self.redis.xinfo_groups(STREAM) if await self.redis.exists(STREAM) else []
        if not any(g["name"] == GROUP for g in groups):
            await self.redis.xgroup_create(STREAM, GROUP, id="0", mkstream=True)

    async def depth(self) -> int:
        """Waiting + running: finished jobs are deleted, so the stream holds only these."""
        return await self.redis.xlen(STREAM)

    async def submit(self, job: dict) -> bool:
        # Check-then-add isn't atomic, so a burst can pass the limit by a few jobs:
        # fine for a bound whose job is to stop latency growing without limit.
        if await self.depth() >= self.limit:
            return False
        await self.redis.xadd(STREAM, {"job": json.dumps(job)})
        return True

    async def next_job(self, consumer: str, block_ms: int = 1000) -> tuple[str, dict] | None:
        _, claimed, _ = await self.redis.xautoclaim(STREAM, GROUP, consumer, self.claim_idle_ms,
                                                    start_id="0-0", count=1)
        for entry_id, fields in claimed:
            job = json.loads(fields["job"])
            if await self.deliveries(entry_id) > self.max_deliveries:
                await self.finish(entry_id, job["request_id"],
                                  {"request_id": job["request_id"], "status": "error", "reply": POISON_REPLY})
                return None
            return entry_id, job
        reply = await self.redis.xreadgroup(GROUP, consumer, {STREAM: ">"}, count=1, block=block_ms)
        if not reply:
            return None
        entry_id, fields = reply[0][1][0]
        return entry_id, json.loads(fields["job"])

    async def deliveries(self, entry_id: str) -> int:
        pending = await self.redis.xpending_range(STREAM, GROUP, min=entry_id, max=entry_id, count=1)
        return pending[0]["times_delivered"] if pending else 0

    async def finish(self, entry_id: str, request_id: str, row: dict) -> bool:
        """True if this call delivered the reply; False if an earlier run already had."""
        delivered = await self.finish_script(
            keys=[f"{config.REDIS_PREFIX}result:{request_id}", done_key(request_id), STREAM],
            args=[json.dumps(row), config.RESULT_TTL_S, GROUP, entry_id])
        return bool(delivered)

    async def wait_result(self, request_id: str, timeout_s: float) -> dict | None:
        popped = await self.redis.blpop([done_key(request_id)], timeout=timeout_s)
        return json.loads(popped[1]) if popped else None
