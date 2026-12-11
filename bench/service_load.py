"""Stage 4c load runs: open-loop arrivals against the whole service, with kills and outages.

  .venv\\Scripts\\python -m bench.service_load steady [--seconds 60] [--rate-scale 1.0] [--embed remote]

Arrival times are fixed before the run (Poisson, seeded by the scenario name) and requests
go out on them whether or not earlier ones came back. A closed loop (send, wait, send) lets
a slow service slow the arrivals down and hide its own queueing (coordinated omission), so
latency here counts from the *scheduled* time, and every row records how late the generator
itself sent it. A run whose generator lagged is marked invalid.

Writes results/service/load/<scenario>.jsonl (one row per request) and <scenario>.meta.json.
"""
import argparse
import asyncio
import json
import math
import random
import time
from collections import Counter
from functools import partial

import httpx

from bench.stack import Stack, free_mb, latest_footprint, plan_counts, require_free_memory, running
from groundswell import config
from groundswell.evals.questions import load_questions
from groundswell.utils import fine_timer, percent, percentile, read_jsonl

OUT = LOAD_DIR = config.RESULTS_DIR / "service" / "load"
ARRIVAL_GRID_S = 0.1   # the peak rate is found on this grid; every scenario's steps are longer
REQUEST_TIMEOUT_S = config.DEADLINE_S["reasoning"] + config.REPLY_GRACE_S + 5   # the API answers by then
REJECTED = (429, 503)

# Rates are multiples of config.LOAD_BASE_RATE (per second), set from the ramp.
SCENARIOS = {
    "smoke": {"seconds": 30, "rate": lambda t: 0.3},
    "steady": {"seconds": 300, "rate": lambda t: 0.6},
    "burst": {"seconds": 300, "rate": lambda t: 2.0 if t % 100 >= 70 else 0.4},
    "outage": {"seconds": 240, "rate": lambda t: 0.6,
               "knob_changes": [(60, {"error_rate": 1.0}), (120, {"error_rate": 0.0})]},
    "shard_kill": {"seconds": 240, "rate": lambda t: 0.6, "kills": [(60, "shard:1")]},
    "replica_kill": {"seconds": 240, "rate": lambda t: 0.6, "kills": [(60, "replica:0:1")]},
    "worker_kill": {"seconds": 240, "rate": lambda t: 0.6, "kills": [(60, "worker:0")]},
}


# ---- the schedule -----------------------------------------------------------------------
def arrivals(rate_per_s, seconds: float, rng: random.Random) -> list[float]:
    """Poisson arrivals by thinning: draw gaps at the peak rate, keep each with probability
    rate(t) / peak. Gaps drawn at the current rate could jump straight over a short burst."""
    peak = max(rate_per_s(i * ARRIVAL_GRID_S) for i in range(math.ceil(seconds / ARRIVAL_GRID_S)))
    times, t = [], 0.0
    while (t := t + rng.expovariate(peak)) < seconds:
        if rng.random() < rate_per_s(t) / peak:
            times.append(t)
    return times


def pick_user(rng: random.Random) -> str:
    """One heavy user sends LOAD_HEAVY_SHARE of the traffic; the rest is spread over light users."""
    if rng.random() < config.LOAD_HEAVY_SHARE:
        return "heavy"
    return f"user{rng.randrange(config.LOAD_USERS)}"


def scenario_rate(scenario: str, rate_scale: float):
    return lambda t: rate_scale * config.LOAD_BASE_RATE * SCENARIOS[scenario]["rate"](t)


def build_schedule(scenario: str, seconds: float, rate_scale: float, questions: list[dict]) -> list[dict]:
    rng = random.Random(scenario)   # same arrivals, questions and users every time a scenario reruns
    return [{"at": t, "question": rng.choice(questions)["question"], "user": pick_user(rng)}
            for t in arrivals(scenario_rate(scenario, rate_scale), seconds, rng)]


def client_limits(peak_rate: float, deadline_s: float) -> httpx.Limits:
    """Enough connections for everything that can be in flight at the peak, twice over: a pool
    that runs out queues requests inside the client, where the service's latency can't see it."""
    in_flight = math.ceil(peak_rate * (deadline_s + config.REPLY_GRACE_S))
    return httpx.Limits(max_connections=2 * in_flight + 10, max_keepalive_connections=2 * in_flight + 10)


# ---- sending ----------------------------------------------------------------------------
async def post_ask(client: httpx.AsyncClient, question: str, user: str) -> tuple[int, dict]:
    try:
        reply = await client.post(f"http://127.0.0.1:{config.API_PORT}/ask",
                                  json={"question": question, "user_id": user})
    except httpx.TimeoutException:
        return 0, {"error": "client_timeout"}
    except httpx.TransportError:
        return 0, {"error": "connection_failed"}   # the API itself is down
    return reply.status_code, reply.json()


async def send_one(post, item: dict, t0: float, clock=time.monotonic) -> dict:
    sent = clock()
    http, body = await post(item["question"], item["user"])
    done = clock()
    due = t0 + item["at"]
    return {"scheduled_s": round(item["at"], 3), "user": item["user"],
            "send_lag_ms": round((sent - due) * 1000, 1), "latency_ms": round((done - due) * 1000, 1),
            "http": http, "error": body.get("error"), "status": body.get("status"),
            "outcome": body.get("outcome"), "level": body.get("level"), "queued_ms": body.get("queued_ms"),
            "cache": bool(body.get("cache"))}


async def sleep_until(moment: float):
    await asyncio.sleep(max(0.0, moment - time.monotonic()))


async def at_time(moment: float, action):
    await sleep_until(moment)
    return await action()


async def drive(schedule: list[dict], spec: dict, stack: Stack, seconds: float, peak_rate: float):
    """Send the schedule; run the scenario's kills and knob changes at their times."""
    fine_timer()   # asyncio.sleep must mean milliseconds, not Windows' 15.6 ms tick
    t0 = time.monotonic() + config.LOAD_START_DELAY_S
    events = []
    limits = client_limits(peak_rate, config.DEADLINE_S["reasoning"])
    async with httpx.AsyncClient(limits=limits, timeout=REQUEST_TIMEOUT_S) as client:
        async def kill(t, target):
            names = await asyncio.to_thread(stack.kill, target)
            events.append({"t": t, "kill": target, "killed": names})

        async def change(t, knobs):
            await client.post(f"http://127.0.0.1:{config.STANDIN_PORT}/admin/knobs", json=knobs)
            events.append({"t": t, "knobs": knobs})

        side = [at_time(t0 + t, partial(kill, t, target)) for t, target in spec.get("kills", [])]
        side += [at_time(t0 + t, partial(change, t, knobs)) for t, knobs in spec.get("knob_changes", [])]
        side_tasks = [asyncio.create_task(job) for job in side]
        sends = []
        for item in schedule:
            await sleep_until(t0 + item["at"])
            sends.append(asyncio.create_task(send_one(partial(post_ask, client), item, t0)))
        rows = await asyncio.gather(*sends)
        await asyncio.gather(*side_tasks)
    return rows, events


# ---- summaries --------------------------------------------------------------------------
def count(rows: list[dict], test) -> int:
    return sum(1 for r in rows if test(r))


def share(rows: list[dict], test) -> float:
    return count(rows, test) / len(rows) if rows else 0.0


def summarise(rows: list[dict], seconds: float) -> dict:
    served = [r for r in rows if r["http"] == 200]
    latencies = [r["latency_ms"] for r in served]
    waits = [r["queued_ms"] for r in served if r["queued_ms"] is not None]
    heavy = [r for r in rows if r["user"] == "heavy"]
    light = [r for r in rows if r["user"] != "heavy"]
    lag_p99 = percentile([r["send_lag_ms"] for r in rows], 99)
    return {
        "n": len(rows), "served_per_s": len(served) / seconds if seconds else 0.0,
        "p50_ms": percentile(latencies, 50), "p95_ms": percentile(latencies, 95), "p99_ms": percentile(latencies, 99),
        "queue_wait_p95_ms": percentile(waits, 95),
        "rejected_share": share(rows, lambda r: r["http"] in REJECTED),
        "timeout_share": share(rows, lambda r: r["http"] == 504),
        "failed_share": share(rows, lambda r: r["http"] not in (200, 504, *REJECTED)),
        "cache_share": share(served, lambda r: r["cache"]),
        "level_mix": dict(Counter(r["level"] for r in served if r["level"])),
        "heavy_rejected_share": share(heavy, lambda r: r["http"] in REJECTED),
        "light_rejected_share": share(light, lambda r: r["http"] in REJECTED),
        # counts, so the report can show every share with its n
        "rejected_n": count(rows, lambda r: r["http"] in REJECTED),
        "not_served_n": count(rows, lambda r: r["http"] not in (200, *REJECTED)),
        "heavy_n": len(heavy), "heavy_rejected_n": count(heavy, lambda r: r["http"] in REJECTED),
        "light_n": len(light), "light_rejected_n": count(light, lambda r: r["http"] in REJECTED),
        "send_lag_p99_ms": lag_p99,
        "valid": lag_p99 is None or lag_p99 <= config.LOAD_MAX_SEND_LAG_MS,
    }


def windowed(rows: list[dict], edges: list[float], seconds: float) -> list[dict]:
    """summarise() per window between event times: before, during and after a kill or outage."""
    bounds = [0, *edges, seconds]
    return [{"from": lo, "to": hi, **summarise([r for r in rows if lo <= r["scheduled_s"] < hi], hi - lo)}
            for lo, hi in zip(bounds, bounds[1:])]


# ---- the ramp ---------------------------------------------------------------------------
def ramp_rates() -> list[float]:
    rates, rate = [], config.RAMP_START_RATE
    while rate <= config.RAMP_MAX_RATE:
        rates.append(rate)
        rate *= 2
    return rates


def sustained(step: dict) -> bool:
    """Served in time, almost nothing lost, and a queue that isn't growing: a step where latency
    still fits but the queue keeps growing would fail if it ran a little longer."""
    first, second = step["queue_wait_first_half_p95_ms"] or 0, step["queue_wait_second_half_p95_ms"] or 0
    lost = step["rejected_share"] + step["timeout_share"] + step["failed_share"]
    return (step["valid"] and step["p95_ms"] is not None and step["p95_ms"] <= config.DEADLINE_S["lookup"] * 1000
            and lost <= config.RAMP_MAX_FAIL_SHARE
            and second <= max(config.RAMP_QUEUE_GROWTH * first, config.RAMP_QUEUE_FLOOR_MS))


def knee(steps: list[dict]) -> dict | None:
    """The last sustained step before the first one that wasn't: the most this stack sustains."""
    best = None
    for step in steps:
        if not sustained(step):
            break
        best = step
    return best


def ramp_loop(rates: list[float], run_step) -> list[dict]:
    steps = []
    for rate in rates:
        steps.append(run_step(rate))
        if not sustained(steps[-1]):
            break   # past the knee: more load only adds queueing
    return steps


def cpu_by_role(before: dict, after: dict) -> dict[str, float]:
    """CPU seconds spent during a step, per role (processes killed mid-step drop out)."""
    spent = Counter()
    for name, usage in after.items():
        if name in before:
            spent[usage["role"]] += usage["cpu_s"] - before[name]["cpu_s"]
    return dict(spent)


def served_waits_p95(rows: list[dict]):
    return percentile([r["queued_ms"] for r in rows if r["http"] == 200 and r["queued_ms"] is not None], 95)


def step_summary(rows: list[dict], rate: float, seconds: float, usage_before: dict, usage_after: dict) -> dict:
    half = seconds / 2
    s = summarise(rows, seconds)
    served = s["served_per_s"] * seconds
    cpu = cpu_by_role(usage_before, usage_after)
    return {"rate": rate, "seconds": seconds, **s,
            "queue_wait_first_half_p95_ms": served_waits_p95([r for r in rows if r["scheduled_s"] < half]),
            "queue_wait_second_half_p95_ms": served_waits_p95([r for r in rows if r["scheduled_s"] >= half]),
            "cpu_util": {role: spent / seconds for role, spent in cpu.items()},
            "cpu_s_per_served": {role: spent / served for role, spent in cpu.items()} if served else {}}


def append_rows(path, rows: list[dict]):
    with path.open("a", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def ramp_schedule(rate: float, seconds: float, questions: list[dict]) -> list[dict]:
    """A constant rate from many users: the per-user in-flight cap is for fairness, and must not
    be what stops the ramp."""
    rng = random.Random(f"ramp-{rate}")
    return [{"at": t, "question": rng.choice(questions)["question"], "user": f"ramp{rng.randrange(config.RAMP_USERS)}"}
            for t in arrivals(lambda t: rate, seconds, rng)]


def run_ramp(embed: str, step_s: float):
    require_free_memory()
    counts = plan_counts(free_mb(), latest_footprint(embed))
    questions = load_questions("dev")
    OUT.mkdir(parents=True, exist_ok=True)
    steps_path, rows_path = OUT / "ramp.steps.jsonl", OUT / "ramp.jsonl"
    steps_path.write_text("", encoding="utf-8")   # each ramp replaces the last one
    rows_path.write_text("", encoding="utf-8")
    stack = Stack(**counts, embed=embed)
    with running(stack):
        def run_step(rate):
            schedule = ramp_schedule(rate, step_s, questions)
            before = stack.usage()
            rows, _ = asyncio.run(drive(schedule, {}, stack, step_s, rate))
            result = {**step_summary(rows, rate, step_s, before, stack.usage()), "counts": counts, "embed": embed}
            append_rows(steps_path, [result])
            append_rows(rows_path, [{"run": f"ramp-{rate}", **r} for r in rows])
            print(f"{rate}/s: served {result['served_per_s']:.2f}/s, p95 {result['p95_ms']} ms, "
                  f"sustained {sustained(result)}")
            return result
        steps = ramp_loop(ramp_rates(), run_step)
    best = knee(steps)
    print("knee:", best and best["rate"], "per second")


def ramp_lines(steps: list[dict]) -> list[str]:
    if not steps:
        return ["Not run yet (`python -m bench.service_load ramp`)."]
    best = knee(steps)
    roles = sorted({role for s in steps for role in s["cpu_util"]})
    lines = [f"Each step sends a constant rate for {steps[0]['seconds']:.0f} s on {steps[0]['counts']}; the "
             "rate doubles until a step fails. Sustained = served p95 within the lookup deadline "
             f"({config.DEADLINE_S['lookup']:.0f} s), at most {config.RAMP_MAX_FAIL_SHARE:.0%} lost, and queue wait "
             "not growing between the step's halves. CPU is in cores (1.0 = one core busy).", "",
             "| rate/s | n | served/s | p95 ms | queue p95 1st / 2nd half ms | lost | "
             + " | ".join(f"{r} CPU" for r in roles) + " | sustained |",
             "|" + "---|" * (7 + len(roles))]
    for s in steps:
        lost = s["rejected_n"] + s["not_served_n"]
        lines.append(f"| {s['rate']} | {s['n']} | {s['served_per_s']:.2f} | {ms(s['p95_ms'])} | "
                     f"{ms(s['queue_wait_first_half_p95_ms'])} / {ms(s['queue_wait_second_half_p95_ms'])} | "
                     f"{percent(lost, s['n'])} | " + " | ".join(f"{s['cpu_util'].get(r, 0):.2f}" for r in roles)
                     + f" | {'yes' if sustained(s) else 'no'} |")
    lines += ["", f"Knee: {best['rate']} requests/s ({best['served_per_s']:.2f} served/s)." if best
              else "No step was sustained, not even the first."]
    return lines


# ---- running ----------------------------------------------------------------------------
def redis_commandstats(stack: Stack) -> dict:
    """Calls and server microseconds per Redis command so far (the capacity model reads the delta)."""
    stats = stack.redis.info("commandstats")
    return {name.removeprefix("cmdstat_"): {"calls": v["calls"], "usec": v["usec"]} for name, v in stats.items()}


def stats_delta(before: dict, after: dict) -> dict:
    zero = {"calls": 0, "usec": 0}
    return {cmd: {k: after[cmd][k] - before.get(cmd, zero)[k] for k in ("calls", "usec")} for cmd in after}


def run(scenario: str, seconds: float | None, rate_scale: float, embed: str):
    spec = SCENARIOS[scenario]
    seconds = seconds or spec["seconds"]
    schedule = build_schedule(scenario, seconds, rate_scale, load_questions("dev"))
    peak = max(scenario_rate(scenario, rate_scale)(i * ARRIVAL_GRID_S) for i in range(int(seconds / ARRIVAL_GRID_S)))
    require_free_memory()
    start_free = free_mb()
    counts = plan_counts(start_free, latest_footprint(embed))
    print(f"{scenario}: {len(schedule)} requests over {seconds} s on {counts}")
    stack = Stack(**counts, embed=embed)
    with running(stack):
        usage_start, redis_start = stack.usage(), redis_commandstats(stack)
        rows, events = asyncio.run(drive(schedule, spec, stack, seconds, peak))
        usage_end, redis_end = stack.usage(), redis_commandstats(stack)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{scenario}.jsonl").write_text("".join(json.dumps({"run": scenario, **r}) + "\n" for r in rows),
                                           encoding="utf-8")
    meta = {"scenario": scenario, "seconds": seconds, "rate_scale": rate_scale, "base_rate": config.LOAD_BASE_RATE,
            "counts": counts, "embed": embed, "free_mb_start": round(start_free), "events": events,
            "usage_start": usage_start, "usage_end": usage_end,
            "redis_commandstats_delta": stats_delta(redis_start, redis_end)}
    (OUT / f"{scenario}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(summarise(rows, seconds), indent=1))


# ---- report -----------------------------------------------------------------------------
def load_runs() -> dict:
    runs = {}
    for name in SCENARIOS:
        meta_path = OUT / f"{name}.meta.json"
        if meta_path.exists():
            runs[name] = (json.loads(meta_path.read_text(encoding="utf-8")), read_jsonl(OUT / f"{name}.jsonl"))
    return runs


def ms(value) -> str:
    return "-" if value is None else f"{value:.0f}"


def summary_row(label: str, s: dict) -> str:
    levels = ", ".join(f"{k} {v}" for k, v in sorted(s["level_mix"].items())) or "-"
    return (f"| {label} | {s['n']} | {s['served_per_s']:.2f} | {ms(s['p50_ms'])} | {ms(s['p95_ms'])} | "
            f"{ms(s['p99_ms'])} | {ms(s['queue_wait_p95_ms'])} | {percent(s['rejected_n'], s['n'])} | "
            f"{percent(s['not_served_n'], s['n'])} | {levels} | "
            f"{percent(s['heavy_rejected_n'], s['heavy_n'])} / {percent(s['light_rejected_n'], s['light_n'])} | "
            f"{'yes' if s['valid'] else 'NO'} |")


HEADER = ["| run | n | served/s | p50 ms | p95 ms | p99 ms | queue p95 ms | rejected | timed out or failed | "
          "levels (served) | rejected heavy / light | valid |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]


def load_lines(runs: dict) -> list[str]:
    if not runs:
        return ["Not run yet (`python -m bench.service_load <scenario>`)."]
    first = next(iter(runs.values()))[0]
    lines = [f"Against the stand-in with the provider limits lifted, so the service is what's measured. "
             f"Stack: {first['counts']['shards']} shards x {first['counts']['replicas']} replicas, "
             f"{first['counts']['workers']} answer workers, 1 API (embedding: {first['embed']}). "
             f"Latency counts from each request's scheduled time; a run is valid when the generator "
             f"sent 99% of requests within {config.LOAD_MAX_SEND_LAG_MS} ms of schedule.", "", *HEADER]
    lines += [summary_row(name, summarise(rows, meta["seconds"])) for name, (meta, rows) in runs.items()]
    for name, (meta, rows) in runs.items():
        if meta["events"]:
            edges = sorted({e["t"] for e in meta["events"]})
            what = "; ".join(f"{e['t']:.0f} s: " + (f"killed {', '.join(e['killed'])}" if "kill" in e
                                                    else f"stand-in {e['knobs']}") for e in meta["events"])
            lines += ["", f"**{name}** by window ({what}):", "", *HEADER]
            lines += [summary_row(f"{w['from']:.0f}-{w['to']:.0f} s", w)
                      for w in windowed(rows, edges, meta["seconds"])]
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=[*SCENARIOS, "ramp"])
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--rate-scale", type=float, default=1.0)
    parser.add_argument("--embed", choices=["local", "remote"], default="remote")
    args = parser.parse_args()
    if args.scenario == "ramp":
        run_ramp(args.embed, args.seconds or config.RAMP_STEP_S)
    else:
        run(args.scenario, args.seconds, args.rate_scale, args.embed)


if __name__ == "__main__":
    main()
