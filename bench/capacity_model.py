"""Stage 4c capacity model: what would 100,000 concurrent users need? Projected, not run.

  .venv\\Scripts\\python -m bench.capacity_model     # prints the inputs it found and the projection

Three layers, kept apart in the report (spec section 5): what was *built and run* (separate
processes), what was *measured* (the laptop's ramp, steady run, footprint, Redis counters), and
what is *projected* here from those measurements plus a few stated assumptions.

Little's law: a population of N users who each think Z seconds between questions and wait R
seconds for an answer sends N / (Z + R) questions per second, and arrival rate x R of them are
in flight at any moment. Everything else is that arrival rate times a measured cost per request.
"""
import csv
import json
import math

from bench.service_load import knee, summarise
from groundswell import config
from groundswell.utils import read_jsonl

SERVICE = config.RESULTS_DIR / "service"
LOAD = SERVICE / "load"

ASSUMPTIONS = {
    "concurrent_users": 100_000,          # the interview question's number
    "think_time_s": 60,                   # a person reads an answer for about a minute before the next question
    "cache_hit_rates": (0.0, 0.2, 0.4),   # our test questions repeat far more than real users', so a measured
                                          # hit rate would flatter us; shown as a range instead
    "agent_share": 0.0,                   # stage 5 sends some questions to the research agent
    "target_utilisation": 0.7,            # run every part at 70% so a burst has room (queueing explodes near 100%)
}
WHY = {
    "concurrent_users": "the interview question's number",
    "think_time_s": "a person reads an answer before asking again",
    "cache_hit_rates": "test questions repeat more than real users', so a measured rate would flatter",
    "agent_share": "no agent yet (stage 5)",
    "target_utilisation": "headroom for bursts: waiting grows sharply near 100%",
}
HARD_LIMITS = ("provider quota", "Redis (one core)")   # what more processes can't fix


# ---- inputs -------------------------------------------------------------------------------
def missing(command: str) -> dict:
    return {"value": None, "source": f"not measured: run {command}", "n": 0}


def measured(value, source: str, n: int) -> dict:
    return {"value": value, "source": source, "n": n}


def ramp_inputs() -> dict:
    steps = read_jsonl(LOAD / "ramp.steps.jsonl")
    best = knee(steps)
    if best is None:
        gone = missing("python -m bench.service_load ramp")
        return {"knee_served_per_s": gone, "knee_counts": gone, "cpu_s_per_answer": gone}
    source = "results/service/load/ramp.steps.jsonl (knee step)"
    return {"knee_served_per_s": measured(best["served_per_s"], source, best["n"]),
            "knee_counts": measured(best["counts"], source, best["n"]),
            "cpu_s_per_answer": measured(best["cpu_s_per_served"], source, best["n"])}


def steady_inputs() -> dict:
    rows = read_jsonl(LOAD / "steady.jsonl")
    meta_path = LOAD / "steady.meta.json"
    if not rows or not meta_path.exists():
        gone = missing("python -m bench.service_load steady")
        return {"time_in_system_s": gone, "redis_calls_per_request": gone, "redis_usec_per_request": gone}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    served = summarise(rows, meta["seconds"])
    delta = meta["redis_commandstats_delta"].values()
    n = len(rows)
    return {"time_in_system_s": measured(served["p50_ms"] / 1000, "results/service/load/steady.jsonl (served p50)",
                                         round(served["served_per_s"] * meta["seconds"])),
            "redis_calls_per_request": measured(sum(c["calls"] for c in delta) / n,
                                                "results/service/load/steady.meta.json (INFO commandstats)", n),
            "redis_usec_per_request": measured(sum(c["usec"] for c in delta) / n,
                                               "results/service/load/steady.meta.json (INFO commandstats)", n)}


def token_inputs() -> dict:
    """Tokens per answer that called the model, from the workers' own run files (stand-in,
    whose output sizes are resampled from real Groq calls)."""
    rows = [row for path in sorted((config.RESULTS_DIR / "runs").glob("service_*.csv"))
            for row in csv.DictReader(path.open(encoding="utf-8"))
            if row["status"] == "ok" and int(row["tokens_in"] or 0) > 0]
    if not rows:
        return {"tokens_per_answer": missing("python -m bench.service_load steady (workers write results/runs/service_*.csv)")}
    mean = sum(int(r["tokens_in"]) + int(r["tokens_out"]) for r in rows) / len(rows)
    return {"tokens_per_answer": measured(mean, "results/runs/service_*.csv (answers that called the model)",
                                          len(rows))}


def footprint_inputs() -> dict:
    rows = read_jsonl(SERVICE / "footprint.jsonl")
    if not rows:
        return {"mb_per_process": missing("python -m bench.stack footprint")}
    sizes = {r["role"]: r["peak_mb"] for r in rows}   # the last row per role wins
    return {"mb_per_process": measured(sizes, "results/service/footprint.jsonl (peak in RAM)", len(rows))}


def load_inputs() -> dict:
    return {**ramp_inputs(), **steady_inputs(), **token_inputs(), **footprint_inputs()}


# ---- the projection -----------------------------------------------------------------------
def queue_limit(served_per_s: float, deadline_s: float) -> int:
    """A job further back than this can't be answered before its deadline, so admitting it only
    wastes work: turn it away at once with a retry time instead (Little's law again)."""
    return max(1, math.floor(served_per_s * deadline_s))


def project(inputs: dict, assumptions: dict, hit_rate: float) -> dict:
    values = {key: item["value"] for key, item in inputs.items()}
    if any(v is None for v in values.values()):
        return {key: None for key in ("arrival_per_s", "in_flight", "workers", "worker_speed_per_s", "worker_bound",
                                      "replicas_per_shard", "embed_processes", "api_processes", "redis_ops_per_s",
                                      "redis_cores", "provider_tokens_per_min", "provider_vs_free_tier",
                                      "fleet_ram_gb", "first_to_saturate")}
    use = assumptions["target_utilisation"]
    r = values["time_in_system_s"]
    cpu = values["cpu_s_per_answer"]
    arrival = assumptions["concurrent_users"] / (assumptions["think_time_s"] + r)
    misses = arrival * (1 - hit_rate) * (1 - assumptions["agent_share"])
    # A worker is held back by its slots (Little's law per worker) or its CPU, whichever is lower.
    by_slots, by_cpu = config.WORKER_CONCURRENCY / r, 1 / cpu["worker"] if cpu.get("worker") else math.inf
    speed = min(by_slots, by_cpu)
    shards = values["knee_counts"]["shards"]
    workers = math.ceil(misses / (speed * use))
    replicas = math.ceil(misses * cpu.get("shard", 0) / shards / use)
    redis_cores = arrival * values["redis_usec_per_request"] / 1e6 / use
    tokens_per_min = misses * 60 * values["tokens_per_answer"]
    free_tier = sum(limits["tpm"] for limits in config.PROVIDER_LIMITS.values())
    pressure = {"provider quota": tokens_per_min / free_tier, "Redis (one core)": redis_cores}
    mb = values["mb_per_process"]
    return {"arrival_per_s": arrival, "in_flight": arrival * r, "worker_speed_per_s": speed,
            "worker_bound": "slots" if by_slots <= by_cpu else "CPU", "workers": workers,
            "replicas_per_shard": replicas,
            "embed_processes": math.ceil(misses * cpu.get("embed", 0) / use),
            "api_processes": math.ceil(arrival * cpu.get("api", 0) / use),
            "redis_ops_per_s": arrival * values["redis_calls_per_request"], "redis_cores": redis_cores,
            "provider_tokens_per_min": tokens_per_min, "provider_vs_free_tier": tokens_per_min / free_tier,
            "fleet_ram_gb": (workers * mb.get("worker", 0) + replicas * shards * mb.get("shard", 0)) / 1024,
            "first_to_saturate": max(pressure, key=pressure.get)}


# ---- report -------------------------------------------------------------------------------
def show(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, dict):
        return ", ".join(f"{k} {show(v)}" for k, v in sorted(value.items()))
    if isinstance(value, float):
        return f"{value:,.3f}" if value < 10 else f"{value:,.0f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def capacity_lines(inputs: dict, assumptions: dict) -> list[str]:
    knee_rate, counts = inputs["knee_served_per_s"]["value"], inputs["knee_counts"]["value"]
    lines = [f"**Projected, not run.** No run had {assumptions['concurrent_users']:,} users: this multiplies "
             "measured costs by the arrival rate Little's law gives for that population.", ""]
    if knee_rate is not None:
        lines += [f"Measured: this laptop's stack ({show(counts)}) sustained {knee_rate:.2f} answers/s (ramp "
                  f"knee). Queue limit from it: {queue_limit(knee_rate, config.DEADLINE_S['lookup'])} jobs "
                  f"(answers/s x the {config.DEADLINE_S['lookup']:.0f} s lookup deadline).", ""]
    lines += ["| input | value | source | n |", "|---|---|---|---|"]
    lines += [f"| {key} | {show(item['value'])} | {item['source']} | {item['n']} |" for key, item in inputs.items()]
    lines += ["", "| assumption | value | why |", "|---|---|---|"]
    lines += [f"| {key} | {show(value) if not isinstance(value, tuple) else ', '.join(map(str, value))} | {WHY[key]} |"
              for key, value in assumptions.items()]
    lines += ["", "| cache hit rate | arrivals/s | in flight | answer workers (speed, bound) | replicas per shard | "
                  "Redis ops/s | Redis cores | provider tokens/min | x free tier | RAM GB | first to saturate |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for hit in assumptions["cache_hit_rates"]:
        p = project(inputs, assumptions, hit)
        if p["arrival_per_s"] is None:
            lines.append(f"| {hit:.0%} | - | - | - | - | - | - | - | - | - | inputs missing |")
            continue
        lines.append(f"| {hit:.0%} | {show(p['arrival_per_s'])} | {show(p['in_flight'])} | {p['workers']:,} "
                     f"({p['worker_speed_per_s']:.1f}/s, {p['worker_bound']}) | {p['replicas_per_shard']:,} | "
                     f"{show(p['redis_ops_per_s'])} | {p['redis_cores']:.2f} | {show(p['provider_tokens_per_min'])} | "
                     f"{show(p['provider_vs_free_tier'])} | {show(p['fleet_ram_gb'])} | {p['first_to_saturate']} |")
    lines += ["", f"Hard limits (more processes don't fix them): {', '.join(HARD_LIMITS)}. Everything else "
                  "scales by adding processes."]
    return lines


def main():
    inputs = load_inputs()
    print("\n".join(capacity_lines(inputs, ASSUMPTIONS)))


if __name__ == "__main__":
    main()
