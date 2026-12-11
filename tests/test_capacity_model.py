import math
import re

import pytest

from bench import capacity_model as cap
from groundswell import config


def measured(value, source="results/x.jsonl", n=100):
    return {"value": value, "source": source, "n": n}


def make_inputs(**overrides):
    inputs = {
        "knee_served_per_s": measured(3.2), "knee_counts": measured({"shards": 2, "replicas": 2, "workers": 2}),
        "time_in_system_s": measured(2.0),
        "cpu_s_per_answer": measured({"worker": 0.05, "shard": 0.02, "embed": 0.0, "api": 0.004}),
        "tokens_per_answer": measured(1000), "redis_calls_per_request": measured(14),
        "redis_usec_per_request": measured(40.0), "mb_per_process": measured({"worker": 360, "shard": 270}),
    }
    inputs.update(overrides)
    return inputs


ASSUME = {**cap.ASSUMPTIONS, "concurrent_users": 100_000, "think_time_s": 98, "target_utilisation": 0.5}


def test_littles_law_on_hand_numbers():
    p = cap.project(make_inputs(), {**cap.ASSUMPTIONS, "think_time_s": 60}, hit_rate=0.0)
    assert p["arrival_per_s"] == pytest.approx(100_000 / 62)          # 1,612.9 per second
    assert p["in_flight"] == pytest.approx(100_000 / 62 * 2)          # 3,225.8 at once


def test_a_worker_is_limited_by_its_slots_or_its_cpu_whichever_is_lower():
    p = cap.project(make_inputs(), ASSUME, hit_rate=0.0)
    assert p["worker_speed_per_s"] == pytest.approx(config.WORKER_CONCURRENCY / 2.0)   # slots: 8 / 2 s = 4
    assert p["worker_bound"] == "slots"
    cpu_bound = cap.project(make_inputs(cpu_s_per_answer=measured({"worker": 0.5, "shard": 0.02})), ASSUME, 0.0)
    assert cpu_bound["worker_speed_per_s"] == pytest.approx(2.0) and cpu_bound["worker_bound"] == "CPU"


def test_workers_scale_with_cache_misses_only():
    # 1,000 arrivals/s; 4 answers/s per worker at 50% target use = 2 each
    assert cap.project(make_inputs(), ASSUME, hit_rate=0.0)["workers"] == 500
    assert cap.project(make_inputs(), ASSUME, hit_rate=0.4)["workers"] == 300


def test_shard_replicas_follow_cpu_per_query_on_each_shard():
    # 1,000 misses/s x (0.02 CPU s / 2 shards) / 0.5 = 20 replicas per shard
    assert cap.project(make_inputs(), ASSUME, hit_rate=0.0)["replicas_per_shard"] == 20


def test_redis_load_comes_from_measured_calls_and_server_time():
    p = cap.project(make_inputs(), ASSUME, hit_rate=0.0)
    assert p["redis_ops_per_s"] == pytest.approx(14_000)
    assert p["redis_cores"] == pytest.approx(1000 * 40e-6 / 0.5)   # 0.08 of a core


def test_provider_tokens_use_the_real_groq_limits(monkeypatch):
    """Load runs lift config.LIMITS; the projection must still compare with Groq's real quota."""
    monkeypatch.setattr(config, "LIMITS", {m: dict(config.UNLIMITED_LIMITS) for m in config.LIMITS})
    p = cap.project(make_inputs(), ASSUME, hit_rate=0.0)
    free_tier = sum(limits["tpm"] for limits in config.PROVIDER_LIMITS.values())
    assert p["provider_tokens_per_min"] == pytest.approx(1000 * 60 * 1000)
    assert p["provider_vs_free_tier"] == pytest.approx(60_000_000 / free_tier)


def test_first_to_saturate_is_the_hard_limit_under_most_pressure():
    assert cap.project(make_inputs(), ASSUME, hit_rate=0.0)["first_to_saturate"] == "provider quota"
    busy_redis = make_inputs(tokens_per_answer=measured(0.0001), redis_usec_per_request=measured(5000.0))
    assert cap.project(busy_redis, ASSUME, hit_rate=0.0)["first_to_saturate"] == "Redis (one core)"


def test_a_missing_input_is_reported_not_invented():
    inputs = make_inputs(time_in_system_s=cap.missing("python -m bench.service_load steady"))
    p = cap.project(inputs, ASSUME, hit_rate=0.0)
    assert p["workers"] is None and p["arrival_per_s"] is None
    text = "\n".join(cap.capacity_lines(inputs, ASSUME))
    assert "not measured: run python -m bench.service_load steady" in text


def test_every_input_line_names_its_source_and_n():
    lines = cap.capacity_lines(make_inputs(), ASSUME)
    input_rows = [l for l in lines if l.startswith("| ") and "results/x.jsonl" in l]
    assert len(input_rows) == len(make_inputs())
    assert all("| 100 |" in l for l in input_rows)


def test_queue_limit_is_throughput_times_deadline():
    assert cap.queue_limit(3.2, 10) == 32
    assert cap.queue_limit(0.05, 10) == 1   # never zero: one job can always wait


def test_lines_say_projected_and_never_claim_serving_100000():
    text = "\n".join(cap.capacity_lines(make_inputs(), ASSUME))
    assert "projected, not run" in text.lower()
    assert not re.search(r"(served|handled|handles|serves)\s+100,000", text, re.IGNORECASE)
