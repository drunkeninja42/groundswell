"""The token budget in Redis: every worker process draws from the same buckets."""
import asyncio

import httpx
import pytest

from groundswell import config
from groundswell.limiter import Bucket
from groundswell.service import MODELS, Relay
from groundswell.shared_limiter import RedisBucket, RedisModelLimiter
from standin import server

PER_MINUTE = 600 / config.SAFETY_MARGIN   # 10 per second once the margin is applied


class Clock:
    """A clock the test moves by hand, so refills are exact."""

    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


async def test_redis_bucket_waits_exactly_like_the_local_bucket(redis):
    clock = Clock()
    shared = RedisBucket(redis, "t", PER_MINUTE, clock)
    local = Bucket(PER_MINUTE, clock)
    steps = [("take", 600), ("wait_for", 60), ("tick", 3), ("take", 60), ("wait_for", 100),
             ("give_back", 30), ("tick", 1), ("clamp", 10), ("take", 5), ("wait_for", 50)]
    for op, amount in steps:
        if op == "tick":
            clock.now += amount
            continue
        expected = getattr(local, op)(amount)
        got = await getattr(shared, op)(amount)
        if op in ("take", "wait_for"):
            assert got == pytest.approx(expected, abs=1e-6), (op, amount)


async def test_a_wait_under_one_second_stays_fractional(redis):
    # Redis turns a Lua number reply into an integer: 0.25 would come back as 0.
    bucket = RedisBucket(redis, "t", PER_MINUTE, Clock())
    await bucket.take(600)
    assert await bucket.wait_for(2.5) == pytest.approx(0.25)


async def test_headroom_counts_in_redis_too(redis):
    bucket = RedisBucket(redis, "t", PER_MINUTE, Clock())
    assert await bucket.wait_for(600, headroom=60) == pytest.approx(6)


async def test_two_workers_share_one_budget(redis):
    clock = Clock()
    first = RedisModelLimiter(redis, config.DRAFT_MODEL, clock)
    second = RedisModelLimiter(redis, config.DRAFT_MODEL, clock)
    capacity = config.LIMITS[config.DRAFT_MODEL]["tpm"] * config.SAFETY_MARGIN
    assert await second.wait_for(1_000) == 0
    await first.take(capacity)
    assert await second.wait_for(1_000) > 0


async def test_concurrent_takes_are_never_lost(redis):
    clock = Clock()
    workers = [RedisModelLimiter(redis, config.DRAFT_MODEL, clock) for _ in range(2)]
    capacity = config.LIMITS[config.DRAFT_MODEL]["tpm"] * config.SAFETY_MARGIN
    await asyncio.gather(*(workers[i % 2].take(100) for i in range(20)))
    left = capacity - 20 * 100
    assert await workers[0].tokens.wait_for(left) == 0
    assert await workers[0].tokens.wait_for(left + 1) > 0


async def test_daily_usage_is_shared(redis):
    first = RedisModelLimiter(redis, config.DRAFT_MODEL)
    second = RedisModelLimiter(redis, config.DRAFT_MODEL)
    await first.record_usage(150_000)
    assert await second.day_left(40_000)
    assert not await second.day_left(60_000)


async def test_a_long_429_stops_every_worker(redis):
    clock = Clock()
    first = RedisModelLimiter(redis, config.DRAFT_MODEL, clock)
    second = RedisModelLimiter(redis, config.DRAFT_MODEL, clock)
    await first.mark_day_exhausted(3600)
    assert not await second.day_left(1)
    assert await second.minutes_until_day_frees() == 60


async def test_server_headers_seen_by_one_worker_bind_all(redis):
    clock = Clock()
    first = RedisModelLimiter(redis, config.DRAFT_MODEL, clock)
    second = RedisModelLimiter(redis, config.DRAFT_MODEL, clock)
    await first.sync_from_headers({"x-ratelimit-remaining-tokens": "500",
                                   "x-ratelimit-remaining-requests": "0"})
    assert await second.tokens.wait_for(501) > 0
    assert not await second.day_left(1)


async def test_settle_returns_unused_tokens(redis):
    clock = Clock()
    limiter = RedisModelLimiter(redis, config.DRAFT_MODEL, clock)
    capacity = config.LIMITS[config.DRAFT_MODEL]["tpm"] * config.SAFETY_MARGIN
    await limiter.take(1_000)
    await limiter.settle(unused_tokens=400, unused_requests=1)
    assert await limiter.tokens.wait_for(capacity - 600) == 0
    assert await limiter.tokens.wait_for(capacity - 599) > 0


@pytest.mark.parametrize("engine", config.ENGINES)
async def test_the_relay_answers_with_redis_limiters(redis, engine, monkeypatch, tmp_path):
    from groundswell.retrieve import Retriever
    monkeypatch.setattr(config, "BASE_URL", "http://standin/openai/v1")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    server.STATE.clear()
    server.KNOBS.update(tpm=8_000, rpm=30, tpd=200_000, rpd=1_000, error_rate=0.0, hang_rate=0.0,
                        slow_rate=0.0, check_fail_rate=0.0, not_in_papers_rate=0.0)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app))
    limiters = {model: RedisModelLimiter(redis, model) for model in MODELS}
    relay = Relay(Retriever(), client, scenario="test", source="stand-in", engine=engine, limiters=limiters)
    row = await relay.handle("What is the ratio loss in dynamic chunking?")
    assert row["status"] == "ok"
    assert int(await redis.get(limiters[config.DRAFT_MODEL].day_key("tokens"))) > 0
