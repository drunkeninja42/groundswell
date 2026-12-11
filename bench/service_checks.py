"""Stage 4b measurements: does one budget in Redis hold across processes, and what does a Redis call cost?

  .venv\\Scripts\\python -m bench.service_checks limiter     # 3 processes, private vs shared bucket
  .venv\\Scripts\\python -m bench.service_checks redis_ops   # round-trip time of PING and one bucket take

Both start their own fake Redis server (bench.fake_redis) unless --redis-url is given
(e.g. the portable Redis started from bench/redis-local.conf), and every row records
which server it ran on.
"""
import argparse
import asyncio
import json
import subprocess
import sys
import time

import redis
import redis.asyncio as redis_asyncio

from groundswell import config
from groundswell.limiter import Bucket
from groundswell.shared_limiter import RedisBucket
from groundswell.utils import append_jsonl, percentile, read_jsonl

OUT = config.RESULTS_DIR / "service"
FAKE_PORT = 6391
FAKE_SERVER = "fakeredis 2.41 (bench.fake_redis)"
PROCESSES = 3
SECONDS = 20
PER_MINUTE = 600   # small on purpose: the bucket must run dry many times within the run
AMOUNT = 10
START_DELAY_S = 5  # every process starts taking at the same moment, after all have loaded
OPS_N = 1000


# ---- one hammering process ------------------------------------------------------------
async def hammer(url: str, mode: str, key: str, start_at: float, seconds: float) -> int:
    """Take AMOUNT at a time as fast as the bucket allows, the way the Relay does
    (take, then wait what it says); count what was sent inside the window."""
    redis = redis_asyncio.from_url(url, decode_responses=True)
    if mode == "shared":
        bucket = RedisBucket(redis, key, PER_MINUTE)
    else:
        bucket = Bucket(PER_MINUTE, clock=time.time)
    await asyncio.sleep(max(0.0, start_at - time.time()))
    granted = 0
    while True:
        wait = await bucket.take(AMOUNT) if mode == "shared" else bucket.take(AMOUNT)
        await asyncio.sleep(wait)
        if time.time() - start_at > seconds:
            break
        granted += AMOUNT
    await redis.aclose()
    return granted


# ---- experiments --------------------------------------------------------------------------
def start_fake_redis(port: int) -> subprocess.Popen:
    proc = subprocess.Popen([sys.executable, "-m", "bench.fake_redis", "--port", str(port)],
                            stdout=subprocess.PIPE, text=True)
    proc.stdout.readline()   # "fake Redis listening ..." = ready
    return proc


def run_limiter(url: str, server: str):
    for mode in ("private", "shared"):
        start_at = time.time() + START_DELAY_S
        key = f"{config.REDIS_PREFIX}bench:{mode}:{int(start_at)}"
        procs = [subprocess.Popen([sys.executable, "-m", "bench.service_checks", "hammer", "--redis-url", url,
                                   "--mode", mode, "--key", key, "--start-at", str(start_at)],
                                  stdout=subprocess.PIPE, text=True)
                 for _ in range(PROCESSES)]
        granted = sum(int(proc.communicate()[0].strip()) for proc in procs)
        capacity = PER_MINUTE * config.SAFETY_MARGIN
        allowed = round(capacity + capacity / 60 * SECONDS)   # starts full, then refills
        row = {"mode": mode, "processes": PROCESSES, "seconds": SECONDS, "per_minute": PER_MINUTE,
               "amount": AMOUNT, "granted": granted, "allowed": allowed, "server": server}
        append_jsonl(OUT / "limiter.jsonl", row)
        print(row)


async def time_ops(url: str, server: str):
    redis = redis_asyncio.from_url(url, decode_responses=True)
    bucket = RedisBucket(redis, f"{config.REDIS_PREFIX}bench:ops", 60_000_000)   # never runs dry
    ops = {"PING": redis.ping, "bucket take (Lua)": lambda: bucket.take(1)}
    await bucket.take(1)   # the first script call loads the script
    for name, op in ops.items():
        times = []
        for _ in range(OPS_N):
            started = time.perf_counter()
            await op()
            times.append((time.perf_counter() - started) * 1000)
        row = {"op": name, "n": OPS_N, "p50_ms": round(percentile(times, 50), 2),
               "p99_ms": round(percentile(times, 99), 2), "server": server}
        append_jsonl(OUT / "redis_ops.jsonl", row)
        print(row)
    await redis.aclose()


# ---- report -------------------------------------------------------------------------------
def limiter_lines(rows):
    first = rows[0]
    names = {"private": "one bucket per process", "shared": "one shared bucket in Redis"}
    lines = [f"{first['processes']} processes take {first['amount']} at a time for {first['seconds']} s from "
             f"a budget of {first['per_minute']} per minute. The budget allows "
             f"{first['allowed']} in that time (a full bucket plus its refill).", "",
             "| server | budget | granted | allowed | granted / allowed |", "|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['server']} | {names[row['mode']]} | {row['granted']} | {row['allowed']} | "
                     f"{row['granted'] / row['allowed']:.2f}x |")
    return lines


def redis_ops_lines(rows):
    lines = ["| server | operation | n | p50 ms | p99 ms |", "|---|---|---|---|---|"]
    lines += [f"| {r['server']} | {r['op']} | {r['n']} | {r['p50_ms']} | {r['p99_ms']} |" for r in rows]
    if any(r["server"] == FAKE_SERVER for r in rows):
        lines += ["", "The fake server runs each command (and each whole script) under one lock, one at a "
                      "time like Redis, but in Python: its rows are round trips on this laptop, not Redis speed."]
    return lines


SERVICE_SECTIONS = {"limiter": ("One budget across processes", limiter_lines),
                    "redis_ops": ("Cost of a Redis round trip", redis_ops_lines)}


def load_service_results() -> dict:
    return {name: read_jsonl(OUT / f"{name}.jsonl") for name in SERVICE_SECTIONS}


def service_lines(results: dict) -> list[str]:
    lines = ["", "## The distributed service"]
    for key, (title, render) in SERVICE_SECTIONS.items():
        rows = results.get(key)
        lines += ["", f"### {title}", ""]
        lines += render(rows) if rows else [f"Not run yet (`python -m bench.service_checks {key}`)."]
    return lines


def describe_server(info: dict) -> str:
    """'Redis 8.12.1 (MINGW64_NT-10.0-26300)' from INFO server: the row says what it ran on."""
    return f"Redis {info['redis_version']} ({info['os'].split()[0]})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["limiter", "redis_ops", "hammer"])
    parser.add_argument("--redis-url", help="a running server; default: start a fake one")
    parser.add_argument("--mode", choices=["private", "shared"])
    parser.add_argument("--key")
    parser.add_argument("--start-at", type=float)
    args = parser.parse_args()
    if args.experiment == "hammer":
        print(asyncio.run(hammer(args.redis_url, args.mode, args.key, args.start_at, SECONDS)))
        return

    fake = None if args.redis_url else start_fake_redis(FAKE_PORT)
    url = args.redis_url or f"redis://127.0.0.1:{FAKE_PORT}/0"
    server = FAKE_SERVER if fake else describe_server(redis.Redis.from_url(url).info("server"))
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        if args.experiment == "limiter":
            run_limiter(url, server)
        else:
            asyncio.run(time_ops(url, server))
    finally:
        if fake:
            fake.kill()


if __name__ == "__main__":
    main()
