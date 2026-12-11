"""Stage 4a measurements. Local only, zero Groq tokens.

  .venv\\Scripts\\python -m bench.shard_experiments build      # writes data/shards/v<INDEX_VERSION>
  .venv\\Scripts\\python -m bench.shard_experiments parity     # sharded top 10 == single index?
  .venv\\Scripts\\python -m bench.shard_experiments stats      # local vs global BM25 statistics
  .venv\\Scripts\\python -m bench.shard_experiments bm25       # BM25 scan vs inverted index, same scores?
  .venv\\Scripts\\python -m bench.shard_experiments hedging   # real processes, one replica sometimes slow
  .venv\\Scripts\\python -m bench.shard_experiments batching   # embedding throughput and latency per batch size

All label-free: they compare result lists or time calls on question texts, no gold answers.
"""
import argparse
import asyncio
import itertools
import math
import random
import statistics
import time

import httpx
import numpy as np

from bench.cluster import start_cluster, stop_cluster
from groundswell import config
from groundswell.embed_service import MicroBatcher, query_model
from groundswell.retrieve import Retriever, words
from groundswell.scatter import ShardedRetriever
from groundswell.shards import ShardIndex, build_shards, load_stats, merge_and_fuse, version_dir
from groundswell.utils import append_jsonl, fine_timer, percent, percentile, read_jsonl

OUT = config.RESULTS_DIR / "shards"
REPLICAS = 2
SLOW = {"shard": 0, "replica": 0, "delay_ms": 500, "slow_share": 0.1}   # one replica, sometimes slow
HEDGE_QUERIES = 500
HEDGE_CONCURRENCY = 2   # searches in flight: 2 x 2 shard calls leaves CPU headroom on 8 cores
HEDGE_BLOCK = 50        # queries per turn when the two modes alternate
CALIBRATION_QUERIES = 200
MAX_BATCHES = (1, 4, 16, 64)
CAPACITY_QUERIES = 512    # all sent at once: how many queries per second each batch size can embed
CAPACITY_ROUNDS = 3       # batch sizes take turns, the median round is reported
OPEN_LOOP_QUERIES = 600
LOAD_SHARES = (0.5, 2.0)  # arrival rate as a share of batch size 1's capacity: light load, overload
ARRIVAL_SEED = 7          # same arrival times for every batch size


def question_texts() -> list[str]:
    texts = [q["question"] for q in read_jsonl(config.EVAL_QUESTIONS)]
    return texts + [d["question"] for d in read_jsonl(config.DATA_DIR / "eval" / "drafts.jsonl")]


def fresh(name: str):
    path = OUT / f"{name}.jsonl"
    path.unlink(missing_ok=True)   # free and repeatable, so always a fresh file
    return path


def sharded_top(retriever: Retriever, shards: list[ShardIndex], question: str, k: int) -> list[str]:
    vector = next(iter(retriever.embedder.query_embed([question])))
    replies = [s.top(words(question), vector, config.FUSION_CANDIDATES) for s in shards]
    chunks = retriever.index_for(300).chunks
    return [chunks[row]["id"] for row in merge_and_fuse(replies, config.FUSION_CANDIDATES)[2][:k]]


def run_build(retriever: Retriever, args):
    folder = build_shards(retriever.index_for(300), config.SHARDS, version_dir(config.INDEX_VERSION))
    print(f"{config.SHARDS} shards -> {folder}")


def load_shards(stats: dict | None) -> list[ShardIndex]:
    folder = version_dir(config.INDEX_VERSION)
    return [ShardIndex(folder / f"shard{s}", stats) for s in range(config.SHARDS)]


def run_parity(retriever: Retriever, args):
    shards = load_shards(load_stats(version_dir(config.INDEX_VERSION)))
    path = fresh("parity")
    for text in question_texts():
        single = [h["id"] for h in retriever.search(text, "A", "hybrid", k=10)]
        append_jsonl(path, {"question": text, "same_top10": sharded_top(retriever, shards, text, 10) == single,
                            "shards": config.SHARDS, "candidates": config.FUSION_CANDIDATES})


def run_stats(retriever: Retriever, args):
    """What goes wrong if each shard used its own BM25 statistics."""
    folder = version_dir(config.INDEX_VERSION)
    path = fresh("stats")
    texts = question_texts()
    tops = {}
    for kind, stats in (("global", load_stats(folder)), ("local", None)):
        shards = load_shards(stats)
        tops[kind] = [sharded_top(retriever, shards, t, 4) for t in texts]
        del shards   # one set of shards in memory at a time
    for text, right, wrong in zip(texts, tops["global"], tops["local"]):
        append_jsonl(path, {"question": text, "same_top4": right == wrong,
                            "chunks_changed": len(set(right) - set(wrong)), "shards": config.SHARDS})


def run_bm25(retriever: Retriever, args):
    """BM25 scoring per query: rank_bm25's loop over every chunk vs the inverted index.
    The two take turns on each query, so laptop drift lands on both."""
    index = retriever.index_for(300)
    path = fresh("bm25")
    scorers = {"rank_bm25": index.bm25.get_scores, "postings": index.postings.scores}
    times = {name: [] for name in scorers}
    same = 0
    for text in question_texts():
        query = words(text)
        scores = {}
        for name, score in scorers.items():
            started = time.perf_counter()
            scores[name] = score(query)
            times[name].append((time.perf_counter() - started) * 1000)
        same += bool(np.array_equal(scores["rank_bm25"], scores["postings"]))   # the same floats, not just order
    for name, measured in times.items():
        append_jsonl(path, {"method": name, "chunks": len(index.chunks), **tail(measured), "same_scores": same})


def tail(times_ms: list[float]) -> dict:
    return {"n": len(times_ms), **{f"p{p}_ms": round(percentile(times_ms, p), 1) for p in (50, 95, 99)}}


async def timed_scatters(remote: ShardedRetriever, bodies: list[dict], shard_times: list | None = None) -> list:
    """Run every body through the shards with HEDGE_CONCURRENCY workers; times in ms.
    `shard_times`, if given, collects each single shard call's time (to set the hedge threshold)."""
    queue = iter(bodies)   # shared by the workers: each body is taken once
    targets = list(range(len(remote.replicas)))
    times = []

    async def timed_shard(shard, body):
        started = time.perf_counter()
        await remote.ask_shard(shard, body)
        shard_times.append((time.perf_counter() - started) * 1000)

    async def worker():
        for body in queue:
            started = time.perf_counter()
            if shard_times is None:
                await remote.scatter(body, targets)
            else:
                await asyncio.gather(*(timed_shard(s, body) for s in targets))
            times.append((time.perf_counter() - started) * 1000)

    await asyncio.gather(*(worker() for _ in range(HEDGE_CONCURRENCY)))
    return times


FINE_TIMER = "fine (1 ms)"
COARSE_TIMER = "coarse (Windows default, ~15.6 ms)"   # rows from before the timer was recorded


def hedging_base() -> dict:
    return {"shards": config.SHARDS, "replicas": REPLICAS, "slow": SLOW, "concurrency": HEDGE_CONCURRENCY,
            "hedge_budget": config.HEDGE_BUDGET, "timer": FINE_TIMER}


async def measure_hedging(urls: list[list[str]], bodies: list[dict], path):
    base = hedging_base()

    def remote(client, hedge_after_s):
        return ShardedRetriever(urls, {}, None, None, client, hedge_after_s=hedge_after_s)

    async with httpx.AsyncClient(timeout=None) as client:
        # Calibrate: the hedge threshold is the p95 of one shard call, measured without hedging.
        shard_times = []
        await timed_scatters(remote(client, math.inf), bodies[:CALIBRATION_QUERIES], shard_times)
        hedge_ms = percentile(shard_times, 95)
        modes = {"no hedging": remote(client, math.inf), "hedged": remote(client, hedge_ms / 1000)}
        times = {name: [] for name in modes}
        # The modes take turns on the same queries, block by block, so drift on a busy
        # laptop (heat, other programs) lands on both instead of on whichever ran second.
        for start in range(0, len(bodies), HEDGE_BLOCK):
            for name, retriever in modes.items():
                times[name] += await timed_scatters(retriever, bodies[start:start + HEDGE_BLOCK])
        for name, retriever in modes.items():
            append_jsonl(path, {**base, "mode": name, **tail(times[name]), "hedges": retriever.hedges,
                                "shard_calls": retriever.calls, "hedge_after_ms": round(hedge_ms, 1),
                                "calibration": tail(shard_times)})


def run_hedging(retriever: Retriever, args):
    texts = list(itertools.islice(itertools.cycle(question_texts()), HEDGE_QUERIES))
    vectors = retriever.embedder.query_embed(texts)
    bodies = [{"words": words(t), "vector": v.tolist(), "n": config.FUSION_CANDIDATES, "paper": None}
              for t, v in zip(texts, vectors)]
    path = fresh("hedging")
    fine_timer()   # a 70 ms hedge delay must mean 70 ms, not the next 15.6 ms tick after it
    urls, processes = start_cluster(config.SHARDS, REPLICAS, SLOW)
    try:
        asyncio.run(measure_hedging(urls, bodies, path))
    finally:
        stop_cluster(processes)


async def saturate(batcher: MicroBatcher, texts: list[str]) -> float:
    """Queries per second when every query arrives at once."""
    started = time.perf_counter()
    await asyncio.gather(*(batcher.embed(t) for t in texts))
    return len(texts) / (time.perf_counter() - started)


async def open_loop(batcher: MicroBatcher, texts: list[str], rate: float) -> list[float]:
    """Queries arrive on a Poisson schedule whatever the service is doing (open loop), like
    real users. Latency counts from each query's scheduled arrival, so a send that the busy
    loop delayed still counts its delay (no coordinated omission)."""
    rng = random.Random(ARRIVAL_SEED)
    offsets = itertools.accumulate(rng.expovariate(rate) for _ in texts)
    loop = asyncio.get_running_loop()
    start = loop.time()
    latencies = []

    async def one(text, due):
        await batcher.embed(text)
        latencies.append((loop.time() - due) * 1000)

    tasks = []
    for text, offset in zip(texts, offsets):
        await asyncio.sleep(max(0.0, start + offset - loop.time()))
        tasks.append(asyncio.create_task(one(text, start + offset)))
    await asyncio.gather(*tasks)
    return latencies


def run_batching(retriever: Retriever, args):
    model = query_model()
    model(["warm up"])   # the first call loads the model; keep it out of the timings
    texts = question_texts()
    path = fresh("batching")
    base = {"max_wait_ms": config.EMBED_MAX_WAIT_MS}

    def batcher(max_batch):
        return MicroBatcher(model, max_batch, config.EMBED_MAX_WAIT_MS)

    # A batch is padded to its longest text, so mixed lengths waste work. "one length" repeats a
    # single question: the batching gain with no padding at all, to show how much padding costs.
    capacity_texts = {"questions": list(itertools.islice(itertools.cycle(texts), CAPACITY_QUERIES)),
                      "one length": [texts[0]] * CAPACITY_QUERIES}
    rounds = {(kind, b): [] for kind in capacity_texts for b in MAX_BATCHES}
    for _ in range(CAPACITY_ROUNDS):
        for kind, b in rounds:
            rounds[kind, b].append(asyncio.run(saturate(batcher(b), capacity_texts[kind])))
    for (kind, b), per_s in rounds.items():
        append_jsonl(path, {**base, "kind": "capacity", "texts": kind, "max_batch": b, "n": CAPACITY_QUERIES,
                            "rounds": CAPACITY_ROUNDS, "per_s": round(statistics.median(per_s), 1)})

    single = statistics.median(rounds["questions", 1])
    open_texts = list(itertools.islice(itertools.cycle(texts), OPEN_LOOP_QUERIES))
    for share in LOAD_SHARES:
        for b in MAX_BATCHES:
            service = batcher(b)
            latencies = asyncio.run(open_loop(service, open_texts, share * single))
            append_jsonl(path, {**base, "kind": "open_loop", "max_batch": b, "load_share": share,
                                "rate_per_s": round(share * single, 1), **tail(latencies),
                                "mean_batch": round(statistics.mean(service.batch_sizes), 1)})


# ---- the report section ------------------------------------------------------------------
def load_shard_results() -> dict:
    return {name: read_jsonl(OUT / f"{name}.jsonl") for name in SHARD_SECTIONS}


def parity_lines(rows):
    same = sum(r["same_top10"] for r in rows)
    return [f"Sharded top 10 equals the single index on {percent(same, len(rows))} of question texts "
            f"({rows[0]['shards']} shards, {rows[0]['candidates']} candidates per method)."]


def stats_lines(rows):
    changed = sum(not r["same_top4"] for r in rows)
    return [f"With each shard's own BM25 statistics instead of the corpus-wide ones, the top 4 changed "
            f"on {percent(changed, len(rows))} of question texts."]


def hedging_lines(rows):
    first = rows[0]
    slow = first["slow"]
    lines = [f"{first['shards']} shards x {first['replicas']} replicas as separate processes, "
             f"{first['concurrency']} searches in flight. One replica is slowed by {slow['delay_ms']} ms on "
             f"{round(slow['slow_share'] * 100)}% of its requests. Hedge after {first['hedge_after_ms']} ms "
             f"(p95 of one shard call), budget {round(first['hedge_budget'] * 100)}% of calls. "
             f"The modes alternate in blocks over the same queries. "
             f"Timer: {first.get('timer', COARSE_TIMER)}.", "",
             "| mode | n | p50 ms | p95 ms | p99 ms | extra calls |", "|---|---|---|---|---|---|"]
    return lines + [f"| {r['mode']} | {r['n']} | {r['p50_ms']} | {r['p95_ms']} | {r['p99_ms']} "
                    f"| {percent(r['hedges'], r['shard_calls'])} |" for r in rows]


def bm25_lines(rows):
    names = {"rank_bm25": "rank_bm25 (scans every chunk)", "postings": "inverted index"}
    first = rows[0]
    return [f"BM25 scoring of one query over {first['chunks']} chunks; the two take turns on each question text. "
            f"The inverted index gives identical scores on {percent(first['same_scores'], first['n'])} of them.", "",
            "| scorer | n | p50 ms | p95 ms | p99 ms |", "|---|---|---|---|---|"] + \
           [f"| {names[r['method']]} | {r['n']} | {r['p50_ms']} | {r['p95_ms']} | {r['p99_ms']} |" for r in rows]


def batching_lines(rows):
    capacity = {(r["texts"], r["max_batch"]): r for r in rows if r["kind"] == "capacity"}
    loaded = [r for r in rows if r["kind"] == "open_loop"]
    first = next(iter(capacity.values()))
    lines = [f"Query embedding with micro-batching, batch window {first['max_wait_ms']} ms. Capacity: "
             f"n={first['n']} queries sent at once, median of {first['rounds']} rounds. A batch is padded to "
             f"its longest text; \"one length\" repeats one question, so nothing is padded.", "",
             "| max batch | queries/s (real questions) | queries/s (one length) |", "|---|---|---|"]
    sizes = sorted({b for _, b in capacity})
    lines += [f"| {b} | {capacity['questions', b]['per_s']} | {capacity['one length', b]['per_s']} |" for b in sizes]
    lines += ["", "Latency under open-loop Poisson arrivals, counted from each query's scheduled arrival. "
              "The rate is a multiple of what batch size 1 can do.", "",
              "| arrivals/s | max batch | n | p50 ms | p95 ms | p99 ms | mean batch |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['rate_per_s']} ({r['load_share']:g}x) | {r['max_batch']} | {r['n']} | {r['p50_ms']} "
              f"| {r['p95_ms']} | {r['p99_ms']} | {r['mean_batch']} |" for r in loaded]
    return lines


SHARD_SECTIONS = {"parity": ("Parity with the single index", parity_lines),
                  "stats": ("Global vs local BM25 statistics", stats_lines),
                  "bm25": ("BM25 scoring: scan vs inverted index", bm25_lines),
                  "hedging": ("Replicas and hedging", hedging_lines),
                  "batching": ("Embedding micro-batching", batching_lines)}


def shard_lines(results: dict) -> list[str]:
    lines = ["", "## Sharded retrieval"]
    for key, (title, render) in SHARD_SECTIONS.items():
        rows = results.get(key)
        lines += ["", f"### {title}", ""]
        lines += render(rows) if rows else [f"Not run yet (`python -m bench.shard_experiments {key}`)."]
    return lines


EXPERIMENTS = {"build": run_build, "parity": run_parity, "stats": run_stats, "bm25": run_bm25,
               "hedging": run_hedging, "batching": run_batching}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=EXPERIMENTS)
    args = parser.parse_args()
    fine_timer()   # millisecond waits (batch window, hedge delay) must mean milliseconds on Windows too
    OUT.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS[args.experiment](Retriever(), args)
    print(f"done -> {OUT}")


if __name__ == "__main__":
    main()
