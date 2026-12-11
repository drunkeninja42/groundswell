"""Our outbound rate limiter: pace calls to stay just under Groq's limits.

A Bucket holds "tokens" (or requests) that refill at a steady rate. Taking more
than is there puts the bucket into debt; the debt divided by the refill rate is
exactly how long the caller must wait. So "wait = tokens reserved ahead of you /
refill rate" falls straight out of the bucket.

ModelLimiter keeps the buckets inside one process. shared_limiter.RedisModelLimiter
keeps them in Redis so every worker draws from one budget. Both have the same async
interface, so the Relay takes either.
"""
import time

from groundswell import config


class Bucket:
    def __init__(self, per_minute: float, clock=time.monotonic):
        self.clock = clock
        self.set_limit(per_minute)
        self.level = self.capacity   # start full
        self.updated = clock()

    def set_limit(self, per_minute: float):
        self.capacity = per_minute * config.SAFETY_MARGIN
        self.rate = self.capacity / 60   # refill per second

    def _refill(self):
        now = self.clock()
        self.level = min(self.capacity, self.level + (now - self.updated) * self.rate)
        self.updated = now

    def wait_for(self, amount: float, headroom: float = 0) -> float:
        """Seconds until `amount` would be available, without taking it."""
        self._refill()
        shortfall = amount + headroom - self.level
        return max(0.0, shortfall / self.rate)

    def take(self, amount: float) -> float:
        """Reserve `amount` now (possibly going into debt); returns seconds to wait."""
        wait = self.wait_for(amount)
        self.level -= amount
        return wait

    def clamp(self, remaining: float):
        """Never believe we have more room than the server says we have.
        This makes our bucket follow whatever algorithm Groq really uses (window or bucket),
        and stops a fresh bucket from allowing ~2x the limit in its first minute."""
        self._refill()
        self.level = min(self.level, remaining)

    def give_back(self, amount: float):
        """Return an unused reservation (call finished smaller, or was cancelled)."""
        self._refill()
        self.level = min(self.capacity, self.level + amount)

    def settle(self, unused: float):
        """Positive: give back what wasn't used. Negative: we overspent, so take the rest now."""
        if unused > 0:
            self.give_back(unused)
        else:
            self.take(-unused)


class ModelLimiter:
    """Per-minute buckets plus per-day counters for one model."""

    def __init__(self, model: str):
        limits = config.LIMITS[model]
        self.model = model
        self.tokens = Bucket(limits["tpm"])
        self.requests = Bucket(limits["rpm"])
        self.day_tokens_used = 0
        self.day_tokens_limit = limits["tpd"]
        self.day_requests_left = limits["rpd"]
        self.day_exhausted_until = 0.0   # monotonic time; set when a long 429 tells us

    async def sync_from_headers(self, headers):
        """Groq's headers cover tokens-per-MINUTE and requests-per-DAY only (no RPM, no TPD)."""
        if "x-ratelimit-limit-tokens" in headers:
            self.tokens.set_limit(float(headers["x-ratelimit-limit-tokens"]))
        if "x-ratelimit-remaining-tokens" in headers:
            self.tokens.clamp(float(headers["x-ratelimit-remaining-tokens"]))
        if "x-ratelimit-remaining-requests" in headers:
            self.day_requests_left = int(headers["x-ratelimit-remaining-requests"])

    async def record_usage(self, tokens: int):
        """Count tokens per day ourselves — there is no header for it."""
        self.day_tokens_used += tokens

    async def mark_day_exhausted(self, retry_after_s: float):
        self.day_exhausted_until = time.monotonic() + retry_after_s

    async def minutes_until_day_frees(self) -> int | None:
        """Only known if a 429 told us (retry-after). None means we don't know."""
        seconds = self.day_exhausted_until - time.monotonic()
        return max(1, round(seconds / 60)) if seconds > 0 else None

    async def day_left(self, tokens_needed: int) -> bool:
        if time.monotonic() < self.day_exhausted_until:
            return False
        enough_tokens = self.day_tokens_used + tokens_needed <= self.day_tokens_limit
        return enough_tokens and self.day_requests_left > 0

    async def wait_for(self, tokens: int, headroom: int = 0) -> float:
        return max(self.tokens.wait_for(tokens, headroom), self.requests.wait_for(1))

    async def take(self, tokens: int) -> float:
        return max(self.tokens.take(tokens), self.requests.take(1))

    async def settle(self, unused_tokens: float, unused_requests: int):
        self.tokens.settle(unused_tokens)
        self.requests.settle(unused_requests)
