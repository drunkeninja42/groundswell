"""A circuit breaker: when the model service keeps failing, stop calling it for a while.

  closed     calls go through; N failures in a row open it
  open       calls are refused at once (no timeouts piling up); after open_s it half-opens
  half_open  exactly one trial call goes through: success closes it, failure opens it again

Retries help with a blip; they make an outage worse (every request waits out its
timeouts, then retries into the same broken service). The breaker turns "slow and
failing" into "fast and degraded": callers get the passages reply straight away.
One breaker per process: each worker judges the service from its own calls.
"""
import math
import time

from groundswell import config


class CircuitBreaker:
    def __init__(self, failures_to_open: int = config.BREAKER_FAILURES,
                 open_s: float = config.BREAKER_OPEN_S, clock=time.monotonic):
        self.failures_to_open = failures_to_open
        self.open_s = open_s
        self.clock = clock
        self.failures = 0
        self.opened_at = None      # None = closed
        self.trial_running = False

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if self.clock() - self.opened_at >= self.open_s else "open"

    def allow(self) -> bool:
        state = self.state
        if state == "closed":
            return True
        if state == "half_open" and not self.trial_running:
            self.trial_running = True
            return True
        return False

    def record(self, ok: bool):
        self.trial_running = False
        if ok:
            self.failures, self.opened_at = 0, None
            return
        self.failures += 1
        if self.opened_at is not None or self.failures >= self.failures_to_open:
            self.opened_at = self.clock()   # a failed trial starts a new pause

    def retry_in_s(self) -> int:
        if self.opened_at is None:
            return 0
        return max(0, math.ceil(self.opened_at + self.open_s - self.clock()))
