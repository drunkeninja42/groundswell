import pytest

from groundswell import config
from groundswell.limiter import Bucket, ModelLimiter


def test_debt_becomes_wait_time():
    bucket = Bucket(600 / config.SAFETY_MARGIN)   # 600 per minute after the margin = 10 per second
    assert bucket.take(600) == pytest.approx(0, abs=0.01)
    # The bucket is empty; 60 more must wait 6 seconds of refill.
    assert bucket.wait_for(60) == pytest.approx(6, abs=0.05)


def test_give_back_restores_capacity():
    bucket = Bucket(600 / config.SAFETY_MARGIN)
    bucket.take(600)
    bucket.give_back(600)
    assert bucket.wait_for(600) == pytest.approx(0, abs=0.01)


def test_headroom_makes_new_arrivals_wait_longer():
    bucket = Bucket(600 / config.SAFETY_MARGIN)
    assert bucket.wait_for(600, headroom=60) == pytest.approx(6, abs=0.05)


async def test_header_sync_changes_token_limit():
    limiter = ModelLimiter(config.DRAFT_MODEL)
    await limiter.sync_from_headers({"x-ratelimit-limit-tokens": "4000", "x-ratelimit-remaining-requests": "7"})
    assert limiter.tokens.capacity == pytest.approx(4000 * config.SAFETY_MARGIN)
    assert limiter.day_requests_left == 7


async def test_day_exhausted_after_long_429():
    limiter = ModelLimiter(config.DRAFT_MODEL)
    assert await limiter.day_left(1000)
    await limiter.mark_day_exhausted(3600)
    assert not await limiter.day_left(1000)


async def test_bucket_never_believes_more_than_the_server_says():
    limiter = ModelLimiter(config.DRAFT_MODEL)
    await limiter.sync_from_headers({"x-ratelimit-remaining-tokens": "500"})
    assert limiter.tokens.level <= 500


async def test_settle_gives_back_what_was_not_used_and_takes_the_overspend():
    limiter = ModelLimiter(config.DRAFT_MODEL)
    capacity = limiter.tokens.capacity
    await limiter.take(1_000)
    await limiter.settle(unused_tokens=400, unused_requests=0)
    assert limiter.tokens.level == pytest.approx(capacity - 600, abs=1)
    await limiter.settle(unused_tokens=-100, unused_requests=0)
    assert limiter.tokens.level == pytest.approx(capacity - 700, abs=1)
