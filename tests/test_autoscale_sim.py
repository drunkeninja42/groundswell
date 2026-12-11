import pytest

from bench import autoscale_sim as sim
from groundswell import config

FIXED = sim.Policy("fixed", lambda tick: 0)


def every(gap_s: float, seconds: float) -> list[float]:
    return [i * gap_s for i in range(int(seconds / gap_s))]


def run(arrivals, policy=FIXED, mu=2.0, cpu=0.1, startup=5.0, start=1, low=1, high=8, seconds=None):
    return sim.simulate(arrivals, mu_per_s=mu, cpu_s_per_job=cpu, startup_s=startup, policy=policy,
                        start_workers=start, min_workers=low, max_workers=high,
                        seconds=seconds or (arrivals[-1] if arrivals else 10))


def test_load_below_capacity_never_waits():
    result = run(every(1.0, 100))   # 1 per second, one worker serves 2 per second
    assert result["wait_p95_s"] == 0


def test_overload_with_fixed_workers_grows_the_wait():
    """3 arrive per second, 2 are served: the queue grows by 1 a second, so after 100 s the
    last person waits about 300 / 2 - 100 = 50 s."""
    result = run(every(1 / 3, 100))
    assert result["max_wait_s"] == pytest.approx(50, rel=0.05)


def test_an_added_worker_serves_nothing_before_it_has_started():
    result = run(every(1 / 6, 120), policy=sim.queue_rule(high_per_worker=2, low_per_worker=0), startup=7.0)
    added = [w for w in result["workers_log"] if w["added"] > 0]
    assert added, "overload should add a worker"
    for worker in added:
        starts = [j["start"] for j in result["jobs"] if j["worker"] == worker["id"]]
        assert starts and min(starts) >= worker["added"] + 7.0


def test_cpu_rule_does_not_scale_workers_that_mostly_wait():
    """Each job costs 1 ms of CPU: even a worker busy all the time sits near 0% CPU."""
    result = run(every(1 / 6, 120), policy=sim.cpu_rule(high=0.7, low=0.3), cpu=0.001, low=1)
    assert result["max_workers_used"] == 1
    assert result["max_wait_s"] > 30


def test_queue_rule_keeps_the_wait_down_under_the_same_overload():
    result = run(every(1 / 6, 120), policy=sim.queue_rule(high_per_worker=2, low_per_worker=0), cpu=0.001)
    assert result["max_workers_used"] >= 3
    assert result["wait_p95_s"] < 15


def test_scale_down_stops_at_the_minimum_and_waits_for_the_cooldown():
    result = run(every(2.0, 300), policy=sim.queue_rule(high_per_worker=50, low_per_worker=1),
                 start=4, low=2, seconds=300)
    removed = sorted(w["removed"] for w in result["workers_log"] if w["removed"] is not None)
    assert len(removed) == 2   # 4 -> 2, never below the minimum
    assert removed[1] - removed[0] >= config.AUTOSCALE_COOLDOWN_S


def test_worker_seconds_counts_paid_time():
    assert run([], start=2, low=2, seconds=10)["worker_seconds"] == pytest.approx(20)


def test_over_deadline_share_counts_waiting_plus_service():
    result = run(every(1 / 3, 100))
    assert 0 < result["over_deadline_share"] < 1
    assert result["over_deadline_n"] == sum(1 for j in result["jobs"]
                                            if j["start"] + 0.5 - j["arrival"] > config.DEADLINE_S["lookup"])


def test_policies_from_measurements_set_thresholds_without_tuning():
    queue, cpu = sim.policies(mu_per_s=2.0)
    assert queue.name == "queue depth" and cpu.name == "CPU"
    tick = sim.Tick(t=0, workers=1, queue_depth=int(2.0 * config.AUTOSCALE_TARGET_WAIT_S) + 1, busy=1, cpu_util=0)
    assert queue.decide(tick) == 1


def test_autoscale_lines_show_each_policy_with_n():
    rows = [{"trace": "burst", "policy": "queue depth", "n": 400, "wait_p95_s": 1.2, "max_wait_s": 3.0,
             "over_deadline_n": 4, "worker_seconds": 900, "max_workers_used": 5, "mu_per_s": 2.0,
             "cpu_s_per_job": 0.05, "startup_s": 11.0},
            {"trace": "burst", "policy": "CPU", "n": 400, "wait_p95_s": 40.0, "max_wait_s": 70.0,
             "over_deadline_n": 200, "worker_seconds": 600, "max_workers_used": 2, "mu_per_s": 2.0,
             "cpu_s_per_job": 0.05, "startup_s": 11.0}]
    text = "\n".join(sim.autoscale_lines(rows))
    assert "| queue depth | 400 | 1.2 | 3.0 | 1.0% (4/400) | 900 | 5 |" in text
    assert "| CPU | 400 | 40.0 | 70.0 | 50.0% (200/400) | 600 | 2 |" in text
    assert "Not run yet" in sim.autoscale_lines([])[0]
