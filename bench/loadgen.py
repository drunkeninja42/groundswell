"""Load scenarios (Tables 2a/2b): simulated people arrive on a schedule and give up when
their hidden patience runs out.

  python -m bench.loadgen --scenario burst --port 8101
  python -m bench.loadgen --scenario steady --real --minutes 10     # small real run

Each run starts its own stand-in on its own port (unless --real), so scenarios can run
in parallel. Rates are per minute; set them from the measured capacity (~3 answers/min).
"""
import argparse
import asyncio
import json
import math
import random
import subprocess
import sys
import time

import httpx

from groundswell import config
from groundswell.service import Relay
from groundswell.retrieve import Retriever
from groundswell.evals.questions import load_questions

# rate(t) in requests per minute, t = minutes since start; `knobs` at start; `change` mid-run.
# Capacity measured on the eval: ~3.8 full requests/min (7,200 usable tokens/min / ~1,900 per request).
SCENARIOS = {
    "steady": {"minutes": 45, "rate": lambda t: 2.5},                               # ~65% of capacity
    "burst": {"minutes": 40, "rate": lambda t: 25 if 5 <= t % 10 < 5.5 else 1.5},   # a burst every 10 min
    "overload": {"minutes": 25, "rate": lambda t: 11},                              # ~3x capacity
    "halved": {"minutes": 45, "rate": lambda t: 2.5, "change": (20, {"tpm": 4_000})},
    "exhausted": {"minutes": 30, "rate": lambda t: 4, "knobs": {"tpd": 60_000}},
    "slow_retry_on": {"minutes": 40, "rate": lambda t: 2.5, "knobs": {"slow_rate": 0.2, "slow_factor": 8}},
    "slow_retry_off": {"minutes": 40, "rate": lambda t: 2.5, "knobs": {"slow_rate": 0.2, "slow_factor": 8},
                       "retry_timeouts": False},
    "smoke": {"minutes": 2, "rate": lambda t: 6},
}


def patience_s(question_type: str) -> float:
    """Hidden from the relay. Median 1.2 x our deadline, so ~1/3 of people give up
    before our own deadline: 'they give up sooner than you expect'."""
    return random.lognormvariate(math.log(1.2 * config.DEADLINE_S[question_type]), 0.5)


def start_standin(port: int, knobs: dict):
    proc = subprocess.Popen([sys.executable, "-m", "standin.server", "--port", str(port),
                             "--knobs", json.dumps(knobs)])
    for _ in range(50):
        try:
            httpx.get(f"http://127.0.0.1:{port}/admin/knobs", timeout=1)
            return proc
        except httpx.TransportError:
            time.sleep(0.2)
    proc.kill()
    raise SystemExit("stand-in did not start")


async def person(relay: Relay, q: dict):
    patience = patience_s(q.get("type", "lookup"))
    try:
        await asyncio.wait_for(relay.handle(q["question"], q["id"], q.get("type"), patience), patience)
    except TimeoutError:
        pass   # they gave up; the relay already recorded the row as `timeout`


async def run(scenario: str, port: int, real: bool, minutes: float | None):
    spec = SCENARIOS[scenario]
    minutes = minutes or spec["minutes"]
    random.seed(scenario)   # same arrivals every time we rerun a scenario
    questions = load_questions("eval")

    proc = None
    if not real:
        proc = start_standin(port, spec.get("knobs", {}))
        config.BASE_URL = f"http://127.0.0.1:{port}/openai/v1"

    retriever = Retriever()
    async with httpx.AsyncClient(timeout=60) as client:
        relay = Relay(retriever, client, scenario=scenario, source="real" if real else "stand-in",
                      run_name=f"{scenario}_{'real' if real else 'standin'}",
                      retry_timeouts=spec.get("retry_timeouts", True))
        # Thinning: draw gaps at the PEAK rate, keep each arrival with probability rate/peak.
        # Drawing gaps from the current rate would let one long quiet gap jump over a burst.
        peak = max(spec["rate"](t / 60) for t in range(int(minutes * 60)))
        people, started, changed = [], time.monotonic(), False
        while (elapsed := (time.monotonic() - started) / 60) < minutes:
            if "change" in spec and not changed and elapsed >= spec["change"][0]:
                await client.post(f"http://127.0.0.1:{port}/admin/knobs", json=spec["change"][1])
                changed = True   # not announced to the relay: it has to notice on its own
                print(f"{elapsed:.1f} min: changed knobs {spec['change'][1]}")
            if random.random() < spec["rate"](elapsed) / peak:
                people.append(asyncio.create_task(person(relay, random.choice(questions))))
            await asyncio.sleep(random.expovariate(peak / 60))
        print(f"{len(people)} people sent; waiting for the last ones to finish")
        await asyncio.gather(*people)
    if proc:
        proc.kill()
    print(f"done: results/runs/{relay.recorder.csv_path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", required=True, choices=SCENARIOS)
    parser.add_argument("--port", type=int, default=8101)
    parser.add_argument("--real", action="store_true", help="real Groq (steady only, small!)")
    parser.add_argument("--minutes", type=float)
    args = parser.parse_args()
    if args.real and args.scenario != "steady":
        raise SystemExit("Only the steady scenario may run against real Groq.")
    asyncio.run(run(args.scenario, args.port, args.real, args.minutes))
