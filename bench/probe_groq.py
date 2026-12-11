"""Learn how the REAL Groq service behaves, with a modest number of calls (design §10.1).

  python -m bench.probe_groq --dry-run      # print the plan and token tally, send nothing
  python -m bench.probe_groq                # run it (needs GROQ_API_KEY in .env)
  python -m bench.probe_groq --only limit   # run one step

Every call is a row in results/runs/probe.csv (scenario probe_*), and every raw
response (status, headers, 429 body) goes to results/probe_raw.jsonl.
"""
import argparse
import asyncio
import time

import httpx

from groundswell import config
from groundswell.ingest import build_chunks
from groundswell.limiter import ModelLimiter
from groundswell.llm import chat
from groundswell.record import Recorder
from groundswell.utils import Deadline, append_jsonl, estimate_tokens, wall_time

SMALL, BIG = config.CHECK_MODEL, config.DRAFT_MODEL
RAW = config.RESULTS_DIR / "probe_raw.jsonl"


def prompt(n_passages: int) -> list[dict]:
    """A realistic prompt: n passages from the papers + a question."""
    text = "\n\n".join(c["text"] for c in build_chunks(300)[:n_passages])
    return [{"role": "user", "content": f"{text}\n\nSummarise the passages above in two sentences."}]


# step name -> list of (model, n_passages, max_tokens, reasoning_effort); run one after another
STEPS = {
    "sequential": [(SMALL, n, 300, "low") for n in (1, 2, 4) for _ in range(8)]
                  + [(BIG, n, 600, "low") for n in (1, 2, 4) for _ in range(4)],
    "reasoning": [(BIG, 2, 600, effort) for effort in ("low", "medium") for _ in range(3)],
    "max_tokens": [(SMALL, 1, 100, "low"), (SMALL, 1, 4000, "low")],
}
PARALLEL_SIZES = (1, 2, 4, 8)            # small model, short prompt
LIMIT_BURST = (SMALL, 4, 2000, "low")    # big enough that ~3 of them break 8K tokens/minute
MAX_RECOVERY_TRIES = 40                  # 2 s apart: gives up after ~80 s


def tally():
    totals = {SMALL: 0, BIG: 0}
    for calls in STEPS.values():
        for model, n, max_tokens, _ in calls:
            totals[model] += estimate_tokens(prompt(n)[0]["content"]) + max_tokens
    totals[SMALL] += sum(PARALLEL_SIZES) * (estimate_tokens(prompt(1)[0]["content"]) + 300)
    totals[SMALL] += 6 * (estimate_tokens(prompt(4)[0]["content"]) + 2000)   # limit step, worst case
    return totals


class Probe:
    def __init__(self, client):
        self.client = client
        self.recorder = Recorder("probe")
        self.limiters = {SMALL: ModelLimiter(SMALL), BIG: ModelLimiter(BIG)}
        # continue numbering across separate --only runs, so request ids stay unique
        existing = self.recorder.csv_path
        self.count = sum(1 for _ in open(existing, encoding="utf-8")) - 1 if existing.exists() else 0

    async def call(self, scenario, model, n_passages, max_tokens, effort):
        """One real call, no retries (we want to SEE every 429), fully recorded."""
        self.count += 1
        start = wall_time()
        result = await chat(self.client, self.limiters[model], model, scenario, prompt(n_passages),
                            max_tokens, Deadline(60), effort, max_attempts=1)
        append_jsonl(RAW, {
            "scenario": scenario, "start_time": start, "model": model, "max_tokens": max_tokens,
            "reasoning_effort": effort, "status": result.status, "ms": round(result.ms),
            "first_token_ms": result.first_token_ms, "first_reasoning_ms": result.first_reasoning_ms,
            "tokens_in": result.tokens_in, "tokens_out": result.tokens_out,
            "reasoning_tokens": result.reasoning_tokens, "retry_after": result.retry_after,
            "headers": result.headers, "body": result.attempts[-1].get("body"),
        })
        row = {
            "request_id": f"probe-{self.count:04d}", "scenario": scenario, "source": "real",
            "start_time": start,
            "first_token_ms": round(result.first_token_ms) if result.first_token_ms else "",
            "total_ms": round(result.ms), "status": result.status, "retries": 0,
            "tokens_in": result.tokens_in, "tokens_out": result.tokens_out,
            "retrieval_setting": "none", "answer_grade": "",
        }
        self.recorder.write(row, {"model": model, "max_tokens": max_tokens, "effort": effort})
        print(f"{scenario:20} {model:22} {result.status:12} {round(result.ms):6} ms  "
              f"in={result.tokens_in} out={result.tokens_out} reasoning={result.reasoning_tokens} "
              f"remaining_tokens={result.headers.get('x-ratelimit-remaining-tokens')}")
        return result

    async def run_steps(self, name):
        for model, n, max_tokens, effort in STEPS[name]:
            await self.call(f"probe_{name}", model, n, max_tokens, effort)
            await asyncio.sleep(2.5)   # stay far below the limits: we're measuring latency, not limits

    async def parallel(self):
        for size in PARALLEL_SIZES:
            await asyncio.gather(*[self.call(f"probe_parallel_{size}", SMALL, 1, 300, "low")
                                   for _ in range(size)])
            await asyncio.sleep(20)   # let the minute window drain between batches

    async def limit(self):
        """Hit the per-minute limit on purpose, then measure how long until it recovers."""
        hit = None
        for _ in range(6):
            result = await self.call("probe_limit", *LIMIT_BURST)
            if result.status == "rate_limited":
                hit = time.perf_counter()
                break
        if hit is None:
            print("no 429 reached — the limit is higher than assumed (worth knowing!)")
            return
        for _ in range(MAX_RECOVERY_TRIES):   # tiny calls every 2 s until one gets through
            await asyncio.sleep(2)
            result = await self.call("probe_recovery", SMALL, 1, 20, "low")
            if result.status == "ok":
                print(f"recovered after {time.perf_counter() - hit:.1f} s")
                return
        print(f"not recovered after {MAX_RECOVERY_TRIES} tries — stopping to save requests")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", choices=["sequential", "reasoning", "max_tokens", "parallel", "limit"])
    args = parser.parse_args()

    print("Planned worst-case tokens:", tally())
    if args.dry_run:
        return
    if not config.API_KEY:
        raise SystemExit("GROQ_API_KEY missing: put it in .env (never in code or chat)")

    async with httpx.AsyncClient(timeout=60) as client:
        probe = Probe(client)
        steps = [args.only] if args.only else ["sequential", "reasoning", "max_tokens", "parallel", "limit"]
        for step in steps:
            print(f"\n== {step}")
            if step in STEPS:
                await probe.run_steps(step)
            else:
                await getattr(probe, step)()
            await asyncio.sleep(60)   # a clean minute window before the next step


if __name__ == "__main__":
    asyncio.run(main())
