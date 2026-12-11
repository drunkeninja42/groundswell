"""The circuit breaker: stop calling a model service that keeps failing, then test it again."""
from groundswell.breaker import CircuitBreaker


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def tripped(clock) -> CircuitBreaker:
    breaker = CircuitBreaker(failures_to_open=3, open_s=10, clock=clock)
    for _ in range(3):
        assert breaker.allow()
        breaker.record(ok=False)
    return breaker


def test_opens_after_consecutive_failures():
    breaker = tripped(Clock())
    assert breaker.state == "open"
    assert not breaker.allow()


def test_a_success_resets_the_count():
    breaker = CircuitBreaker(failures_to_open=3, open_s=10, clock=Clock())
    for ok in (False, False, True, False, False):
        breaker.record(ok=ok)
    assert breaker.state == "closed"


def test_after_the_pause_exactly_one_trial_goes_through():
    clock = Clock()
    breaker = tripped(clock)
    clock.now += 10
    assert breaker.state == "half_open"
    assert breaker.allow()
    assert not breaker.allow()   # the others wait for the trial's result


def test_a_good_trial_closes_it():
    clock = Clock()
    breaker = tripped(clock)
    clock.now += 10
    breaker.allow()
    breaker.record(ok=True)
    assert breaker.state == "closed"
    assert breaker.allow()


def test_a_bad_trial_opens_it_for_another_pause():
    clock = Clock()
    breaker = tripped(clock)
    clock.now += 10
    breaker.allow()
    breaker.record(ok=False)
    assert breaker.state == "open"
    assert breaker.retry_in_s() == 10


def test_retry_time_counts_down():
    clock = Clock()
    breaker = tripped(clock)
    clock.now += 4
    assert breaker.retry_in_s() == 6
