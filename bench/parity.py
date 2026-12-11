"""Do the two engines (plain pipeline, LangGraph graph) behave the same? Zero Groq tokens.

  .venv\\Scripts\\python -m bench.parity

Runs the 18 hand-written questions, 5 times each with a different seed, through
both engines against the in-process stand-in. The stand-in decides failures with
its own random generator (a failed check, a refusal, a server error), so seeding it the
same way before each engine gives both the same model behaviour: any difference
left comes from the engines' control flow. Requests run one at a time, because
running them together would reorder the random draws.

The stand-in is made fast (1 ms to first token) because only behaviour is compared
here; the deadline branches are covered by the scripted tests in tests/test_graph.py.
One line per (question, seed) goes to results/graph/parity.jsonl.
"""
import asyncio

import httpx

from groundswell import config
from groundswell.retrieve import Retriever
from groundswell.service import Relay
from groundswell.utils import append_jsonl, read_jsonl
from standin import server

PARITY_FILE = config.RESULTS_DIR / "graph" / "parity.jsonl"
SEEDS = range(5)
KNOBS = {"check_fail_rate": 0.3, "not_in_papers_rate": 0.1, "error_rate": 0.05}
UNLIMITED = config.UNLIMITED_LIMITS


def is_timing(key: str) -> bool:
    return key == "ms" or key.endswith("_ms") or key in ("start_time", "request_id")


def compare(plain: dict, graph: dict) -> list[str]:
    """Names of the fields where the two runs differ; timing and ids never count."""
    keys = sorted(set(plain) | set(graph))
    return [k for k in keys if not is_timing(k) and plain.get(k) != graph.get(k)]


def summary(row: dict, trace: dict) -> dict:
    """What a run did, without when it did it."""
    return {
        "status": row["status"], "outcome": trace.get("outcome"), "reply": trace["reply"],
        "purposes": [c["purpose"] for c in trace["calls"]],
        "call_statuses": [c["status"] for c in trace["calls"]],
        "tokens": int(row["tokens_in"]) + int(row["tokens_out"]),
        "hits": [h["id"] for h in trace.get("retrieval", {}).get("hits", [])],
        "checks": [(c["round"], c["verdict"]) for c in trace.get("checks", [])],
    }


def make_fast_and_unlimited():
    """The stand-in answers at once and no limiter ever waits: parity is about behaviour."""
    for model in config.LIMITS:
        config.LIMITS[model] = dict(UNLIMITED)
    server.KNOBS.update(**UNLIMITED, slow_rate=0.0, hang_rate=0.0, **KNOBS)
    for calib in server.CALIBRATION["models"].values():
        calib["first_token_ms"], calib["tokens_per_s"] = [1], [100_000]


async def run_one(relay: Relay, question: dict, seed: int) -> dict:
    server.RNG.seed(f"{question['id']}-{seed}")   # each pair gets its own sequence of draws
    row = await relay.handle(question["question"], question_id=question["id"])
    return summary(row, read_jsonl(relay.recorder.traces_path)[-1])


async def main():
    config.BASE_URL = "http://standin/openai/v1"
    make_fast_and_unlimited()
    questions = [q for q in read_jsonl(config.EVAL_QUESTIONS) if q["origin"] == "hand"]
    retriever = Retriever()
    PARITY_FILE.unlink(missing_ok=True)   # free and repeatable, so always a fresh file
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app)) as client:
        relays = {engine: Relay(retriever, client, scenario="parity", source="stand-in",
                                run_name=f"parity_{engine}", force_full=True, engine=engine)
                  for engine in config.ENGINES}
        for engine in config.ENGINES:
            relays[engine].recorder.traces_path.unlink(missing_ok=True)
        differing = 0
        for q in questions:
            for seed in SEEDS:
                runs = {engine: await run_one(relays[engine], q, seed) for engine in config.ENGINES}
                fields = compare(runs["plain"], runs["graph"])
                differing += bool(fields)
                append_jsonl(PARITY_FILE, {"id": q["id"], "seed": seed, "plain": runs["plain"]["outcome"],
                                           "graph": runs["graph"]["outcome"], "differs": fields})
    print(f"{len(questions) * len(SEEDS)} pairs, {differing} differing -> {PARITY_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
