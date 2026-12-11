import json
import subprocess
import sys
import time
import socket

import fakeredis
import psutil
import pytest

from bench.stack import (NotEnoughMemory, PortBusy, check_port_free, flush_load_db, plan_counts,
                         resolve_kill, tree_usage, unbounded_limits)
from bench import stack as stack_module
from groundswell import config

# MB per process, made up for the arithmetic: fixed parts 565, a shard 150, a worker 450.
FOOT = {"redis": 5, "standin": 90, "embed": 250, "api": 110, "shard": 150, "worker": 450, "loadgen": 110}
NAMES = ["redis", "standin", "embed", "shard0r0", "shard0r1", "shard1r0", "shard1r1", "worker0", "worker1", "api"]


def test_plan_counts_meets_the_kill_minimums():
    # 565 fixed + 4 replicas x 150 + 2 workers x 450 = 2,065 <= 2,400 - 300
    assert plan_counts(2400, FOOT, shards=2, reserve_mb=300) == {"shards": 2, "replicas": 2, "workers": 2}


def test_plan_counts_spends_spare_memory_on_workers():
    assert plan_counts(2900, FOOT, shards=2, reserve_mb=300)["workers"] == 3


def test_plan_counts_stops_at_the_worker_cap():
    assert plan_counts(100_000, FOOT, shards=2, reserve_mb=300)["workers"] == config.LOAD_MAX_WORKERS


def test_plan_counts_refuses_when_the_minimum_does_not_fit():
    with pytest.raises(NotEnoughMemory) as error:
        plan_counts(1500, FOOT, shards=2, reserve_mb=300)
    assert error.value.needed_mb == 2065
    assert "2065" in str(error.value)


def test_kill_targets_resolve_to_exact_process_names():
    assert resolve_kill(NAMES, "shard:1") == ["shard1r0", "shard1r1"]
    assert resolve_kill(NAMES, "replica:0:1") == ["shard0r1"]
    assert resolve_kill(NAMES, "worker:0") == ["worker0"]


@pytest.mark.parametrize("target", ["shard:9", "replica:0:7", "worker:5", "api", "everything:1"])
def test_a_kill_that_matches_nothing_is_an_error(target):
    with pytest.raises(ValueError):
        resolve_kill(NAMES, target)


def test_busy_port_is_refused_with_the_port_number():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(PortBusy, match=str(port)):
            check_port_free(port)


def test_free_port_passes():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    check_port_free(port)   # closed again: nothing listens there


def test_flush_wipes_the_load_database_only():
    server = fakeredis.FakeServer()
    main, load = fakeredis.FakeRedis(server=server, db=0), fakeredis.FakeRedis(server=server, db=1)
    main.set("keep", 1)
    load.set("gs:old-run", 1)
    flush_load_db(load)
    assert main.get("keep") == b"1"
    assert load.dbsize() == 0


def test_flush_refuses_database_zero():
    with pytest.raises(ValueError):
        flush_load_db(fakeredis.FakeRedis(db=0))


def test_limits_override_reads_gs_limits(monkeypatch):
    monkeypatch.setenv("GS_LIMITS", json.dumps(unbounded_limits()))
    assert config.config_limits_from_env()[config.DRAFT_MODEL]["tpm"] == config.UNLIMITED_LIMITS["tpm"]
    assert config.PROVIDER_LIMITS[config.DRAFT_MODEL]["tpm"] == 8_000


def test_without_gs_limits_the_real_limits_apply(monkeypatch):
    monkeypatch.delenv("GS_LIMITS", raising=False)
    assert config.config_limits_from_env() == config.PROVIDER_LIMITS
    assert config.config_limits_from_env() is not config.PROVIDER_LIMITS   # a copy: tests mutate LIMITS


def test_usage_counts_the_child_process_a_launcher_starts():
    """On Windows the venv's python.exe is a launcher; the real interpreter is its child.
    The child writes 80 MB, so the pages are really in RAM (not just reserved)."""
    child = "x = b'a' * (80 * 2**20); import time; time.sleep(30)"
    parent = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(30)"
    proc = subprocess.Popen([sys.executable, "-c", parent])
    try:
        for _ in range(40):
            usage = tree_usage(proc.pid)
            if usage["peak_mb"] > 80:
                break
            time.sleep(0.25)
        assert usage["peak_mb"] > 80 and usage["rss_mb"] > 80
        assert set(usage) == {"rss_mb", "peak_mb", "private_mb", "cpu_s"}
    finally:
        for p in psutil.Process(proc.pid).children(recursive=True):
            p.kill()
        proc.kill()


def test_a_run_refuses_to_start_below_the_free_memory_floor(monkeypatch):
    monkeypatch.setattr(stack_module, "free_mb", lambda: config.LOAD_MIN_FREE_MB - 1)
    with pytest.raises(NotEnoughMemory):
        stack_module.require_free_memory()


def test_a_run_starts_above_the_floor(monkeypatch):
    monkeypatch.setattr(stack_module, "free_mb", lambda: config.LOAD_MIN_FREE_MB + 1)
    stack_module.require_free_memory()
