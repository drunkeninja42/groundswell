"""What does LangGraph itself cost per request? Zero Groq tokens.

  .venv\\Scripts\\python -m bench.graph_overhead

Both engines run the same request on a scripted model that answers instantly and a
search that returns at once (the helpers from tests/scripted.py). With no model or
retrieval time left, what remains is each engine's own orchestration, so the
difference between them is the framework's cost. Two paths: a straight answer
(4 nodes) and an answer after one redraft (6 nodes).
"""
import asyncio
import time

from groundswell import config, graph, pipeline
from groundswell.graph import run_graph
from groundswell.pipeline import run_pipeline
from groundswell.utils import append_jsonl, percentile
from tests.scripted import SCENARIOS, run_engine, scripted_search

OVERHEAD_FILE = config.RESULTS_DIR / "graph" / "overhead.jsonl"
REQUESTS = 500
WARMUP = 20
ENGINES = {"plain": run_pipeline, "graph": run_graph}
PATHS = ("answered", "redraft_pass")


async def timings_ms(engine, scenario) -> list[float]:
    for _ in range(WARMUP):   # first runs pay for imports and caches, not orchestration
        await run_engine(engine, scenario)
    times = []
    for _ in range(REQUESTS):
        started = time.perf_counter()
        await run_engine(engine, scenario)
        times.append((time.perf_counter() - started) * 1000)
    return times


async def main():
    pipeline.search_papers = graph.search_papers = scripted_search
    OVERHEAD_FILE.unlink(missing_ok=True)
    for path in PATHS:
        for name, engine in ENGINES.items():
            times = await timings_ms(engine, SCENARIOS[path])
            row = {"path": path, "engine": name, "n": len(times),
                   "p50_ms": round(percentile(times, 50), 3), "p95_ms": round(percentile(times, 95), 3)}
            append_jsonl(OVERHEAD_FILE, row)
            print(row)


if __name__ == "__main__":
    asyncio.run(main())
