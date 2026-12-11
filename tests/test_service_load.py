import random

import pytest

from bench import service_load as load
from bench.stack import Stack
from groundswell import config


def row(http, level=None, user="user1", lag=1.0, at=0.0, queued=0, latency=100.0):
    return {"http": http, "level": level, "user": user, "send_lag_ms": lag, "scheduled_s": at,
            "queued_ms": queued if http == 200 else None, "latency_ms": latency, "cache": False}


def test_arrivals_follow_the_rate():
    times = load.arrivals(lambda t: 5.0, 2000, random.Random("a"))
    assert abs(len(times) - 10_000) < 300
    assert times == load.arrivals(lambda t: 5.0, 2000, random.Random("a"))   # same seed, same schedule
    assert times == sorted(times) and 0 <= times[0] and times[-1] < 2000


def test_arrivals_do_not_skip_a_burst():
    """Gaps drawn at the current rate would let one long quiet gap jump over the burst."""
    rate = lambda t: 50.0 if 100 <= t < 101 else 0.1
    times = load.arrivals(rate, 200, random.Random("b"))
    assert sum(100 <= t < 101 for t in times) >= 35


def test_burst_scenario_doubles_for_thirty_seconds_in_every_hundred():
    rate = load.SCENARIOS["burst"]["rate"]
    assert rate(10) == 0.4 and rate(75) == 2.0 and rate(175) == 2.0 and rate(110) == 0.4


async def test_latency_is_measured_from_the_scheduled_time():
    """The send started 200 ms late and took 100 ms: the person waited 300 ms."""
    async def post(question, user):
        return 200, {"status": "ok", "level": "full", "queued_ms": 5}
    readings = iter([10.2, 10.3])   # clock when sent, clock when the reply came
    result = await load.send_one(post, {"at": 0.0, "question": "q", "user": "u"}, t0=10.0,
                                 clock=lambda: next(readings))
    assert result["send_lag_ms"] == pytest.approx(200)
    assert result["latency_ms"] == pytest.approx(300)
    assert result["http"] == 200 and result["level"] == "full"


def test_client_pool_is_larger_than_the_peak_in_flight():
    limits = load.client_limits(peak_rate=40, deadline_s=20)
    assert limits.max_connections >= 40 * (20 + config.REPLY_GRACE_S)


def test_summarise_counts_rejections_timeouts_and_levels():
    rows = [row(200, "full"), row(200, "full"), row(200, "passages"), row(429), row(503), row(504)]
    s = load.summarise(rows, seconds=10)
    assert s["n"] == 6
    assert s["served_per_s"] == pytest.approx(0.3)
    assert s["rejected_share"] == pytest.approx(2 / 6)
    assert s["timeout_share"] == pytest.approx(1 / 6)
    assert s["level_mix"] == {"full": 2, "passages": 1}
    assert s["valid"] is True


def test_summarise_marks_a_run_invalid_when_the_generator_lagged():
    rows = [row(200, "full", lag=config.LOAD_MAX_SEND_LAG_MS * 3) for _ in range(5)]
    assert load.summarise(rows, seconds=10)["valid"] is False


def test_summarise_splits_rejections_between_heavy_and_light_users():
    rows = [row(429, user="heavy"), row(200, "full", user="heavy"), row(200, "full", user="user3")]
    s = load.summarise(rows, seconds=10)
    assert s["heavy_rejected_share"] == pytest.approx(0.5)
    assert s["light_rejected_share"] == 0


def test_summarise_of_nothing_served_has_no_latency():
    s = load.summarise([row(503), row(503)], seconds=10)
    assert s["p95_ms"] is None and s["served_per_s"] == 0


def test_heavy_user_sends_its_share():
    rng = random.Random("users")
    users = [load.pick_user(rng) for _ in range(10_000)]
    assert abs(users.count("heavy") / 10_000 - config.LOAD_HEAVY_SHARE) < 0.02
    assert len({u for u in users if u != "heavy"}) == config.LOAD_USERS


def test_windowed_splits_at_event_times():
    rows = [row(200, "full", at=t) for t in (10, 59, 61, 100, 130)]
    windows = load.windowed(rows, edges=[60, 120], seconds=180)
    assert [w["n"] for w in windows] == [2, 2, 1]
    assert [(w["from"], w["to"]) for w in windows] == [(0, 60), (60, 120), (120, 180)]


def test_schedule_is_the_same_for_the_same_scenario():
    questions = [{"question": f"q{i}"} for i in range(50)]
    first = load.build_schedule("steady", 60, 1.0, questions)
    assert first == load.build_schedule("steady", 60, 1.0, questions)
    assert first != load.build_schedule("burst", 60, 1.0, questions)


def test_workers_always_point_at_the_stand_in():
    """Real Groq is never load-tested: whatever BASE_URL this process has, workers get the stand-in."""
    env = Stack(shards=1, replicas=1, workers=1).worker_env()
    assert env["BASE_URL"] == f"http://127.0.0.1:{config.STANDIN_PORT}/openai/v1"
    assert "groq" not in env["BASE_URL"]


def test_report_lines_show_each_run_and_kill_windows():
    meta = {"seconds": 180, "counts": {"shards": 2, "replicas": 2, "workers": 2}, "embed": "local",
            "events": [{"t": 60, "kill": "shard:1", "killed": ["shard1r0", "shard1r1"]}]}
    rows = [row(200, "full", at=10), row(200, "passages", at=70), row(503, at=130)]
    lines = load.load_lines({"shard_kill": (meta, rows)})
    text = "\n".join(lines)
    assert "2 shards x 2 replicas, 2 answer workers" in text
    assert "| shard_kill | 3 |" in text
    assert "killed shard1r0, shard1r1" in text
    assert any(line.startswith("| 0-60 s | 1 |") for line in lines)   # before the kill
    assert any(line.startswith("| 60-180 s | 2 |") for line in lines)  # after it
    assert "33.3% (1/3)" in text   # one of three rejected, shown with its n


def test_report_says_how_to_run_when_nothing_ran():
    assert "Not run yet" in load.load_lines({})[0]


def step(rate, p95=1000.0, failed=0.0, first=100.0, second=100.0, valid=True, served=1.0):
    return {"rate": rate, "p95_ms": p95, "rejected_share": failed, "timeout_share": 0.0, "failed_share": 0.0,
            "queue_wait_first_half_p95_ms": first, "queue_wait_second_half_p95_ms": second, "valid": valid,
            "served_per_s": served}


def test_sustained_needs_latency_under_the_deadline():
    assert load.sustained(step(1))
    assert not load.sustained(step(1, p95=config.DEADLINE_S["lookup"] * 1000 + 1))


def test_sustained_needs_almost_no_failures():
    assert not load.sustained(step(1, failed=config.RAMP_MAX_FAIL_SHARE + 0.01))


def test_sustained_needs_a_queue_that_is_not_growing():
    assert not load.sustained(step(1, first=1000, second=2000))
    assert load.sustained(step(1, first=0, second=config.RAMP_QUEUE_FLOOR_MS))   # small waits are noise


def test_an_invalid_step_is_not_sustained():
    assert not load.sustained(step(1, valid=False))


def test_knee_is_the_last_sustained_step_before_the_first_failure():
    steps = [step(1), step(2), step(4, p95=99_999), step(8)]
    assert load.knee(steps)["rate"] == 2
    assert load.knee([step(1, p95=99_999)]) is None


def test_ramp_stops_after_the_first_failed_step():
    tried = []
    def run_step(rate):
        tried.append(rate)
        return step(rate, p95=99_999 if rate >= 2 else 1000)
    steps = load.ramp_loop([0.5, 1, 2, 4, 8], run_step)
    assert tried == [0.5, 1, 2]
    assert [s["rate"] for s in steps] == [0.5, 1, 2]


def test_ramp_rates_double_up_to_the_cap():
    rates = load.ramp_rates()
    assert rates[0] == config.RAMP_START_RATE and rates[-1] <= config.RAMP_MAX_RATE
    assert all(b == 2 * a for a, b in zip(rates, rates[1:]))


def test_step_summary_splits_queue_wait_by_half_and_costs_cpu_per_served_request():
    rows = [row(200, "full", at=t, queued=q) for t, q in ((1, 10), (2, 10), (6, 900), (8, 900))]
    before = {"worker0": {"role": "worker", "cpu_s": 1.0}, "shard0r0": {"role": "shard", "cpu_s": 2.0}}
    after = {"worker0": {"role": "worker", "cpu_s": 3.0}, "shard0r0": {"role": "shard", "cpu_s": 2.4}}
    s = load.step_summary(rows, rate=0.4, seconds=10, usage_before=before, usage_after=after)
    assert s["queue_wait_first_half_p95_ms"] == 10 and s["queue_wait_second_half_p95_ms"] == 900
    assert s["cpu_s_per_served"]["worker"] == pytest.approx(0.5)    # 2 s over 4 served
    assert s["cpu_util"]["shard"] == pytest.approx(0.04)             # 0.4 s over 10 s


def test_ramp_lines_name_the_knee_and_show_cpu_per_role():
    def full(rate, p95):
        return {**step(rate, p95=p95), "n": 60, "seconds": 60, "rejected_n": 0, "not_served_n": 0,
                "counts": {"shards": 2, "replicas": 2, "workers": 2}, "cpu_util": {"worker": 0.5, "shard": 0.2}}
    lines = load.ramp_lines([full(1, 900), full(2, 99_999)])
    text = "\n".join(lines)
    assert "Knee: 1 requests/s" in text
    assert "worker CPU" in text and "shard CPU" in text
    assert any(line.startswith("| 2 | 60 |") and line.endswith("| no |") for line in lines)


def test_the_ramp_spreads_load_so_the_per_user_cap_never_binds():
    """With the usual mix the heavy user hits its in-flight cap as the rate climbs, and the ramp
    would stop at the fairness limit instead of the service's capacity."""
    questions = [{"question": f"q{i}"} for i in range(50)]
    schedule = load.ramp_schedule(rate=16, seconds=60, questions=questions)
    users = [item["user"] for item in schedule]
    assert "heavy" not in users
    worst = max(users.count(u) for u in set(users)) / 60 * config.DEADLINE_S["reasoning"]
    assert worst < config.USER_MAX_IN_FLIGHT   # even if every request took the longest deadline
    assert schedule == load.ramp_schedule(rate=16, seconds=60, questions=questions)
