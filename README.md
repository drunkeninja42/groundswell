# Groundswell

Question answering over 300 arXiv papers on LLMs and retrieval. Every answer
cites the passages it came from, and a check rejects an answer whose
citations don't hold up. When nothing in the papers supports an answer, the
service refuses instead of guessing.

The retrieval part is small. Most of the work is in running it as a service:
the index is split into shards with replicas, many workers share one token
budget through Redis, and the service gets worse in steps instead of falling
over when the model provider is slow, down or rate limiting.

Every number below comes from `results/eval/report.md`, which
`python -m bench.eval_report` generates from the raw results in `results/`.
None are typed by hand, and each one shows its sample size.

## Architecture

```
person -> API worker (stateless, any number)
            cache hit?            -> answer now (no tokens)
            user has 3 in flight? -> 429
            queue full?           -> 503 + Retry-After
            else -> Redis Stream -> answer worker (any number)
                                      shared token budget (Redis + Lua)
                                      circuit breaker
                                      LangGraph: retrieve -> draft -> check -> answer | redraft | refuse
                                         |
                                         +-> embedding service (micro-batched)
                                         +-> shard 0 (replica a, b)   BM25 + FAISS per shard,
                                         +-> shard 1 (replica a, b)   merged on raw scores, then RRF
```

| piece | where |
|---|---|
| Corpus fetch and PDF chunking with section and page | `bench/fetch_corpus.py`, `groundswell/ingest.py` |
| Hybrid retrieval (BM25 + FAISS, RRF fusion, cross-encoder re-rank) | `groundswell/retrieve.py` |
| Answer graph (LangGraph) and the plain-Python version it replaced | `groundswell/graph.py`, `groundswell/pipeline.py` |
| Citation check, zero tokens | `groundswell/checks.py` |
| Shards, replicas, hedged requests, scatter-gather | `groundswell/shards.py`, `groundswell/scatter.py`, `groundswell/shard_server.py` |
| Shared token bucket (one Lua script) | `groundswell/shared_limiter.py` |
| Work queue on a Redis Stream, at-least-once with idempotent replies | `groundswell/work_queue.py` |
| Circuit breaker, cache keyed by index version | `groundswell/breaker.py`, `groundswell/cache.py` |
| API and answer workers | `groundswell/api.py`, `groundswell/answer_worker.py` |
| Stand-in for the model provider, with knobs for latency, errors and 429s | `standin/server.py` |
| Benchmarks, load generator, capacity model | `bench/` |

Models: `openai/gpt-oss-120b` drafts answers and `openai/gpt-oss-20b` checks
them, both on Groq's free tier. Embeddings are `BAAI/bge-small-en-v1.5` and
the re-ranker is `ms-marco-MiniLM-L-6-v2`, both on CPU through fastembed.

## Results

### Retrieval

On the labelled eval questions (n = 14 with evidence labels). A hit means
every piece of evidence the question needs is in the top 4.

| method | hit rate | recall@4 | recall@10 | MRR |
|---|---|---|---|---|
| BM25 | 0.214 | 0.321 | 0.393 | 0.364 |
| vector (FAISS) | 0.214 | 0.286 | 0.357 | 0.371 |
| hybrid (RRF) | 0.357 | 0.464 | 0.607 | 0.373 |
| hybrid + re-rank | 0.357 | 0.464 | 0.607 | 0.562 |

Hybrid beats either method alone. The re-ranker doesn't find more evidence.
It moves the right passage higher (MRR 0.373 to 0.562), and it costs about 2
seconds per query on this CPU (p50 2,168 ms against 124 ms, n = 17). With n =
14, these differences are a direction, not a proven result.

### Exact vs approximate vector search

| data | vectors | index | recall@10 | p50 ms |
|---|---|---|---|---|
| this corpus | 10,934 | flat (exact) | 1.000 | 2.83 |
| this corpus | 10,934 | HNSW, efSearch 64 | 0.992 | 0.31 |
| synthetic, corpus-like | 100,000 | flat | 1.000 | 22.01 |
| synthetic, corpus-like | 100,000 | HNSW, efSearch 64 | 0.946 | 0.56 |
| synthetic, random | 100,000 | HNSW, efSearch 1024 | 0.828 | 13.32 |

n = 123 queries (200 for the random set). At 11k vectors an exact search
takes 3 ms, so the index stays exact. Random vectors are much harder for
HNSW than real embeddings, which is why the benchmark uses corpus-like
synthetic data to project growth.

### Sharding

- The sharded top 10 equals the single index on 123 of 123 queries (2 shards).
- Each shard has to score BM25 with corpus-wide statistics. With each shard's
  own statistics, the top 4 changed on 46 of 123 queries.
- Profiling found BM25 scanning every chunk for every query word. An inverted
  index with the same formula gives identical scores on 123 of 123 and takes
  p50 0.6 ms against 131.7 ms.
- Hedging (send a second request after the p95, at most 5% extra calls): p99
  went from 550.9 to 471.2 ms, but p95 rose from 74.4 to 119.5 ms (n = 500
  each). On one laptop the extra requests compete for the same CPU, so I
  report both numbers.

### Shared state across processes

- One token budget: 3 processes took tokens as fast as allowed for 20 s from
  a budget of 600 per minute, which allows 720. With a bucket per process
  they got 2,130 (2.96x over). With one bucket in Redis they got 720.
- A Redis round trip on this laptop: PING p50 0.18 ms, one bucket take (Lua)
  p50 0.26 ms, p99 0.39 ms (n = 1,000 each, Redis 8.12.1).

### LangGraph port

The pipeline was first written in plain Python and then ported to a
LangGraph state graph. Both versions ran on identical scripted model
replies: 0 of 90 runs differed, across 6 outcomes. The framework adds
about 5.3 ms per request at p50 with an instant fake model (n = 500), against
seconds of real model time.

## Design decisions

- **Merge raw scores across shards, then fuse.** A rank from one shard
  doesn't compare with a rank from another; raw scores do, if every shard
  uses the same BM25 statistics.
- **Split by paper with crc32, not Python's `hash()`.** `hash()` is salted
  per process, so two processes would disagree about where a paper lives.
- **A Redis Stream, not a list.** A popped list item is gone if the worker
  dies. A stream keeps the job pending until it's acknowledged, so another
  worker can claim it.
- **At-least-once delivery with an idempotent reply.** The reply is stored
  with `SET NX`, and storing, pushing and acknowledging happen in one Lua
  script, so a job that runs twice still gives one reply.
- **Refill and take in one Lua script.** Redis runs a script with nothing in
  between, so two workers can't both spend the same tokens.
- **Never refuse on partial evidence.** If a shard misses its deadline and
  the remaining hits score low, the reply is "too slow, try again", not "the
  papers don't cover this".
- **Open-loop load.** Arrivals follow a fixed Poisson schedule, and latency
  is counted from when each request was due, so a stalled client can't hide
  its own delay (coordinated omission).
- **Degrade in steps.** Under pressure, requests go from a full answer to a
  lean one, then to the passages without a model answer, then to a fast
  decline. A circuit breaker opens after 5 failures in a row and sends
  passages straight away until a trial call succeeds.

The reasoning for each stage, and its limits, is in `docs/notes/`.

## What isn't measured yet

- **Answer quality on the real model.** The answer and judge pipeline is
  built (`bench/run_eval.py`), but the eval set is small (18 questions), and
  105 drafted questions are waiting for a human review before they're used.
  Answers cost the free tier's daily token budget, so they run in batches.
- **Load and capacity runs.** The load generator, the ramp to the knee, the
  autoscaling replay and the 100,000-user capacity model are built and
  tested (`bench/service_load.py`, `bench/autoscale_sim.py`,
  `bench/capacity_model.py`). The smallest full stack needs about 2.4 GB of
  free RAM, measured per process (`python -m bench.stack footprint`), and
  the runs haven't been done yet. The report shows "not run yet" for them
  rather than estimates.
- **Agents** (multi-step tool use over the corpus) were planned and not built.

## Running it

Built and measured with Python 3.13 on a 4-core Windows laptop. The commands
below use Windows paths; on Linux or macOS use `.venv/bin/`.

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env          # a Groq key is only needed for real-model runs

python -m bench.fetch_corpus    # downloads the 300 PDFs in data/corpus.json (1 arXiv request / 3 s)
python -m groundswell.ingest    # chunks with paper, section and page
python -m bench.shard_experiments build

python -m pytest                # uses fakeredis and the stand-in, no network or key needed
python -m bench.eval_report     # rebuilds results/eval/report.md
```

The multi-process benchmarks need a Redis server on `127.0.0.1:6379`. On
Windows I used a community build of Redis 8 started with
`bench/redis-local.conf`; on Linux or macOS any Redis 7+ works.

Concurrency tests run against `standin/server.py`, never the real provider:
the free tier would rate-limit them, and they would measure Groq's limits
instead of this service.
