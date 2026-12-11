"""Stage 4c autoscaling: replay a recorded arrival trace under two scaling rules.

  .venv\\Scripts\\python -m bench.autoscale_sim --trace burst

Not real autoscaling: a small simulation that asks "if answer workers were added and removed by
this rule, how long would people have waited, and how many worker-seconds would we have paid
for?" Every input is measured: arrival times from a load run, per-worker speed and CPU per job
from the ramp's knee, start-up time from the footprint.

The two rules:
- queue depth: add a worker when the queue per worker would take more than
  AUTOSCALE_TARGET_WAIT_S to clear at the measured speed (what KEDA does on a stream's length).
- CPU: add a worker when average CPU is above AUTOSCALE_CPU_HIGH (Kubernetes' default
  autoscaler, each worker a 1-core pod).
Thresholds come from the measurements and the rule's own definition, not from tuning.
Scale-up happens at most once per tick; scale-down waits AUTOSCALE_COOLDOWN_S between steps
(the stabilisation window Kubernetes uses so a passing lull doesn't remove needed workers).
"""
import argparse
import json
import math
from collections import deque
from dataclasses import dataclass
from typing import Callable

from bench.service_load import knee   # the ramp's own verdict, not a copy of it
from groundswell import config
from groundswell.utils import percent, percentile, read_jsonl

LOAD = config.RESULTS_DIR / "service" / "load"
OUT = config.RESULTS_DIR / "service" / "autoscale.jsonl"


@dataclass
class Tick:
    t: float
    workers: int       # paid for, including ones still starting
    queue_depth: int   # waiting + being served, like the stream's length
    busy: int
    cpu_util: float    # average over started workers, as a share of one core each


@dataclass
class Policy:
    name: str
    decide: Callable[[Tick], int]   # +1 add a worker, -1 remove one, 0 keep


def queue_rule(high_per_worker: float, low_per_worker: float) -> Policy:
    def decide(tick: Tick) -> int:
        per_worker = tick.queue_depth / max(tick.workers, 1)
        return 1 if per_worker > high_per_worker else -1 if per_worker < low_per_worker else 0
    return Policy("queue depth", decide)


def cpu_rule(high: float, low: float) -> Policy:
    return Policy("CPU", lambda tick: 1 if tick.cpu_util > high else -1 if tick.cpu_util < low else 0)


def policies(mu_per_s: float) -> tuple[Policy, Policy]:
    high = mu_per_s * config.AUTOSCALE_TARGET_WAIT_S   # jobs one worker clears in the target wait
    return queue_rule(high, high / 4), cpu_rule(config.AUTOSCALE_CPU_HIGH, config.AUTOSCALE_CPU_LOW)


@dataclass
class Worker:
    id: int
    added: float
    ready: float
    free_at: float
    removed: float | None = None

    def available(self) -> float:
        return max(self.ready, self.free_at)


def simulate(arrivals: list[float], mu_per_s: float, cpu_s_per_job: float, startup_s: float, policy: Policy,
             start_workers: int, min_workers: int, max_workers: int, seconds: float,
             tick_s: float = config.AUTOSCALE_TICK_S, cooldown_s: float = config.AUTOSCALE_COOLDOWN_S) -> dict:
    """One FIFO queue; each worker serves one job at a time in 1 / mu_per_s seconds (mu already
    includes the concurrency inside a real worker). Runs until the trace ends and the queue drains."""
    service_s = 1 / mu_per_s
    workers = [Worker(i, added=0.0, ready=0.0, free_at=0.0) for i in range(start_workers)]
    waiting = deque(sorted(arrivals))
    jobs, timeline = [], []
    t, last_removal = 0.0, -math.inf
    while t < seconds or waiting:
        until = t + tick_s
        while waiting:   # start every job that can start before the next tick, in arrival order
            active = [w for w in workers if w.removed is None]
            worker = min(active, key=Worker.available)
            start = max(waiting[0], worker.available())
            if start > until:
                break
            jobs.append({"arrival": waiting.popleft(), "start": start, "worker": worker.id})
            worker.free_at = start + service_s
        t = until
        active = [w for w in workers if w.removed is None]
        started = [w for w in active if w.ready <= t]
        busy = sum(1 for w in started if w.free_at > t)
        tick = Tick(t, len(active), sum(1 for a in waiting if a <= t) + busy, busy,
                    busy / max(len(started), 1) * mu_per_s * cpu_s_per_job)
        timeline.append({"t": t, "workers": tick.workers, "queue_depth": tick.queue_depth, "cpu_util": tick.cpu_util})
        change = policy.decide(tick)
        if change > 0 and len(active) < max_workers:
            workers.append(Worker(len(workers), added=t, ready=t + startup_s, free_at=t + startup_s))
        elif change < 0 and len(active) > min_workers and t - last_removal >= cooldown_s:
            idle = [w for w in started if w.free_at <= t]
            if idle:
                idle[-1].removed, last_removal = t, t
    waits = [j["start"] - j["arrival"] for j in jobs]
    late = sum(1 for w in waits if w + service_s > config.DEADLINE_S["lookup"])
    return {"n": len(jobs), "wait_p95_s": percentile(waits, 95) or 0.0, "max_wait_s": max(waits, default=0.0),
            "over_deadline_n": late, "over_deadline_share": late / len(jobs) if jobs else 0.0,
            "worker_seconds": sum((w.removed if w.removed is not None else t) - w.added for w in workers),
            "max_workers_used": max(e["workers"] for e in timeline),
            "workers_log": [vars(w) for w in workers], "jobs": jobs, "timeline": timeline}


# ---- from measured files ----------------------------------------------------------------
def measured_inputs() -> dict:
    """Per-worker speed and CPU per job at the ramp's knee; worker start-up from the footprint."""
    best = knee(read_jsonl(LOAD / "ramp.steps.jsonl"))
    if best is None:
        raise SystemExit("no sustained ramp step yet: run python -m bench.service_load ramp")
    workers = best["counts"]["workers"]
    startup = [r["startup_s"] for r in read_jsonl(config.RESULTS_DIR / "service" / "footprint.jsonl")
               if r["role"] == "worker" and r.get("embed") == best["embed"]][-1]
    return {"mu_per_s": best["served_per_s"] / workers, "cpu_s_per_job": best["cpu_s_per_served"]["worker"],
            "startup_s": startup}


def run(trace: str):
    arrivals = [r["scheduled_s"] for r in read_jsonl(LOAD / f"{trace}.jsonl")]
    meta = json.loads((LOAD / f"{trace}.meta.json").read_text(encoding="utf-8"))
    inputs = measured_inputs()
    rows = []
    for policy in policies(inputs["mu_per_s"]):
        result = simulate(arrivals, **inputs, policy=policy, start_workers=1, min_workers=1,
                          max_workers=config.AUTOSCALE_MAX_WORKERS, seconds=meta["seconds"])
        rows.append({"trace": trace, "policy": policy.name, **inputs,
                     **{k: v for k, v in result.items() if k not in ("workers_log", "jobs", "timeline")}})
        print(rows[-1])
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def autoscale_lines(rows: list[dict]) -> list[str]:
    if not rows:
        return ["Not run yet (`python -m bench.autoscale_sim --trace burst`)."]
    first = rows[0]
    lines = [f"A simulation, not a run: the arrival times of the recorded `{first['trace']}` run replayed under "
             f"each rule, starting from 1 worker. Measured inputs: {first['mu_per_s']:.2f} answers/s per worker and "
             f"{first['cpu_s_per_job']:.3f} CPU s per answer (ramp knee), {first['startup_s']:.0f} s for a worker "
             f"to start (footprint). Over deadline = waited + served longer than {config.DEADLINE_S['lookup']:.0f} s.",
             "", "| rule | n | wait p95 s | max wait s | over deadline | worker-seconds | most workers |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['policy']} | {r['n']} | {r['wait_p95_s']:.1f} | {r['max_wait_s']:.1f} | "
              f"{percent(r['over_deadline_n'], r['n'])} | {r['worker_seconds']:.0f} | {r['max_workers_used']} |"
              for r in rows]
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", default="burst")
    run(parser.parse_args().trace)


if __name__ == "__main__":
    main()
