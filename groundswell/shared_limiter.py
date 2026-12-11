"""The token budget in Redis, so every worker process draws from one bucket per model.

Same arithmetic as limiter.Bucket (refill, then take into debt; debt / rate = wait),
but read-refill-write happens inside one Lua script. Redis runs a script start to
finish with nothing in between, so two workers taking at the same moment can never
both read the same level and spend it twice (a lost update).
"""
import math
import time

import redis.asyncio as redis_asyncio

from groundswell import config

DAY_S = 24 * 3600

# KEYS[1] = the bucket (a hash: level, updated). ARGV = now, capacity, rate, op, amount, headroom.
# The wait goes back as a string: Redis turns a Lua number reply into an integer (0.25 -> 0).
BUCKET_SCRIPT = """
local now, capacity, rate = tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3])
local op, amount, headroom = ARGV[4], tonumber(ARGV[5]), tonumber(ARGV[6])
local state = redis.call('HMGET', KEYS[1], 'level', 'updated')
local level = tonumber(state[1]) or capacity
local updated = tonumber(state[2]) or now
level = math.min(capacity, level + math.max(0, now - updated) * rate)
local wait = 0
if op == 'wait' or op == 'take' then
  wait = math.max(0, (amount + headroom - level) / rate)
  if op == 'take' then level = level - amount end
elseif op == 'give' then
  level = math.min(capacity, level + amount)
elseif op == 'clamp' then
  level = math.min(level, amount)
end
redis.call('HSET', KEYS[1], 'level', tostring(level), 'updated', tostring(now))
redis.call('EXPIRE', KEYS[1], 86400)
return tostring(wait)
"""


def connect(url: str | None = None) -> redis_asyncio.Redis:
    return redis_asyncio.from_url(url or config.REDIS_URL, decode_responses=True)


class RedisBucket:
    """limiter.Bucket with its level in Redis. Capacity stays per process: a header
    that changes it is seen by every worker's own calls within seconds."""

    def __init__(self, redis, key: str, per_minute: float, clock=time.time):
        self.key = key
        self.clock = clock   # wall time: every process must read the same clock
        self.script = redis.register_script(BUCKET_SCRIPT)
        self.set_limit(per_minute)

    def set_limit(self, per_minute: float):
        self.capacity = per_minute * config.SAFETY_MARGIN
        self.rate = self.capacity / 60

    async def run(self, op: str, amount: float, headroom: float = 0) -> float:
        reply = await self.script(keys=[self.key],
                                  args=[self.clock(), self.capacity, self.rate, op, amount, headroom])
        return float(reply)

    async def wait_for(self, amount: float, headroom: float = 0) -> float:
        return await self.run("wait", amount, headroom)

    async def take(self, amount: float) -> float:
        return await self.run("take", amount)

    async def give_back(self, amount: float):
        await self.run("give", amount)

    async def clamp(self, remaining: float):
        await self.run("clamp", remaining)

    async def settle(self, unused: float):
        if unused > 0:
            await self.give_back(unused)
        else:
            await self.take(-unused)


class RedisModelLimiter:
    """limiter.ModelLimiter's interface, with every counter shared through Redis."""

    def __init__(self, redis, model: str, clock=time.time):
        limits = config.LIMITS[model]
        self.redis = redis
        self.clock = clock
        self.key = f"{config.REDIS_PREFIX}limit:{model}"
        self.tokens = RedisBucket(redis, f"{self.key}:tokens", limits["tpm"], clock)
        self.requests = RedisBucket(redis, f"{self.key}:requests", limits["rpm"], clock)
        self.day_tokens_limit = limits["tpd"]

    def day_key(self, name: str) -> str:
        day = time.strftime("%Y-%m-%d", time.gmtime(self.clock()))
        return f"{self.key}:{name}:{day}"

    async def sync_from_headers(self, headers):
        """Groq's headers cover tokens-per-MINUTE and requests-per-DAY only (no RPM, no TPD)."""
        if "x-ratelimit-limit-tokens" in headers:
            self.tokens.set_limit(float(headers["x-ratelimit-limit-tokens"]))
        if "x-ratelimit-remaining-tokens" in headers:
            await self.tokens.clamp(float(headers["x-ratelimit-remaining-tokens"]))
        if "x-ratelimit-remaining-requests" in headers:
            await self.redis.set(f"{self.key}:day_requests_left",
                                 int(headers["x-ratelimit-remaining-requests"]), ex=DAY_S)

    async def record_usage(self, tokens: int):
        key = self.day_key("tokens")
        await self.redis.incrby(key, int(tokens))
        await self.redis.expire(key, 2 * DAY_S)

    async def mark_day_exhausted(self, retry_after_s: float):
        await self.redis.set(f"{self.key}:exhausted_until", self.clock() + retry_after_s,
                             ex=math.ceil(retry_after_s))

    async def minutes_until_day_frees(self) -> int | None:
        until = await self.redis.get(f"{self.key}:exhausted_until")
        seconds = float(until) - self.clock() if until else 0
        return max(1, round(seconds / 60)) if seconds > 0 else None

    async def day_left(self, tokens_needed: int) -> bool:
        if await self.minutes_until_day_frees():
            return False
        used = int(await self.redis.get(self.day_key("tokens")) or 0)
        requests_left = await self.redis.get(f"{self.key}:day_requests_left")
        enough_requests = requests_left is None or int(requests_left) > 0
        return used + tokens_needed <= self.day_tokens_limit and enough_requests

    async def wait_for(self, tokens: int, headroom: int = 0) -> float:
        return max(await self.tokens.wait_for(tokens, headroom), await self.requests.wait_for(1))

    async def take(self, tokens: int) -> float:
        return max(await self.tokens.take(tokens), await self.requests.take(1))

    async def settle(self, unused_tokens: float, unused_requests: int):
        await self.tokens.settle(unused_tokens)
        await self.requests.settle(unused_requests)
