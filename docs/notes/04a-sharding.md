# Stage 4a: sharded retrieval

## What I did

One index on one machine stops working when the corpus or the query rate
outgrows it. So I split the index into shards, each one its own process, and
put replicas behind every shard:

```
question -> embed once (micro-batched)
         -> ask every shard in parallel (least-busy replica, hedge if slow)
         -> merge raw scores globally -> RRF fusion -> chunk store (text) -> answer
```

- **Split by paper.** Each paper lives on exactly one shard, at
  `crc32(paper) % shards` (`groundswell/shards.py`). I use crc32, because
  Python's `hash()` is salted per process and two processes would disagree
  about where a paper lives.
- **Shards return raw scores.** Every shard sends its top N BM25 and vector
  candidates with their scores. The caller merges them into one global list
  per method and only then fuses with RRF (`groundswell/scatter.py`).
- **Replicas.** Each call goes to the replica with the fewest requests in
  flight. A replica that errors is replaced right away. One that is slow past
  the p95 gets a hedge: the same request goes to another replica, the first
  answer wins and the loser is cancelled.
- **Partial answers.** A shard that misses its deadline is left out and
  reported by number. The answer is built from the shards that replied, and the
  trace records `missing_shards`.
- **Embedding service** (`groundswell/embed_service.py`). Queries wait up to
  5 ms to share one model call, at most 4 per batch.

## The numbers

From `results/eval/report.md` (generated, never typed):

- **Parity: the sharded top 10 equals the single index on 123 of 123
  question texts** (2 shards, 1,000 candidates per method).
- **Global BM25 statistics matter.** With each shard's own statistics, the
  top 4 changed on 46 of 123 question texts.
- **BM25 as an inverted index: 0.6 ms vs 131.7 ms per query at p50**
  (n = 123, 10,934 chunks), with identical scores on 123 of 123.
- **Hedging with a 5% budget:** p99 went from 550.9 to 471.2 ms (n = 500
  each) for 5% extra calls. p95 got worse, from 74.4 to 119.5 ms.
- **Micro-batching:** batch 4 does 58.1 queries/s against 47.6 for batch 1.
  Batch 16 drops to 42.9. With one repeated question, so no padding, batch 16
  reaches 110.9.

## Decisions I can defend

**Merge raw scores, then fuse.** Ranks don't compare across shards: rank 1
on a shard with three relevant papers is not rank 1 overall. Raw scores do
compare, as long as every shard computes them the same way. A test shows
that fusing on each shard first gives a different answer.

**Global BM25 statistics.** BM25 rewards words that are rare in the whole
corpus. A shard that only knows its own chunks gets the rarity wrong, and the
results moved on 46 of 123 questions. So the builder writes the corpus-wide
idf and average length next to the shards, and every shard scores with them.

**Profile before tuning.** My first hedging run made everything slower. Before
touching hedging I profiled one shard call, and most of it was rank_bm25
looping over every chunk for every query word. An inverted index only touches
the chunks that contain a query word. I kept rank_bm25's formula, in the same
order of operations, so the scores are the same floats. A test checks that.

**Hedging needs a budget.** Without one, about 15% of calls got hedged and
latency went up (a first run, recorded in the build log; its results file was
replaced by the budgeted run). Hedges add load, load pushes more calls past the threshold, and those
trigger more hedges. The fix comes from "The Tail at Scale": at most 5% of
calls may be hedged.

**Report what I measured.** Hedging cut the p99, which is its job, but raised
the p95, because on one laptop the extra requests share the same CPU with
every replica and with the client. On separate machines a hedge costs the
busy replica nothing. I report both numbers and the reason, and I don't tune
until the chart looks good.

**Batch size 4, and why batching barely helps here.** I expected large
batches to win. They lost. I timed the bare model with no batcher, and the
cause was padding: a batch is padded to its longest question, so a 20-token
question is computed as about 45 tokens. With identical questions, batching
gains about 1.5x. On a GPU, or with similar-length questions batched together
(length bucketing), batching pays much more. On this CPU, 4 is the best size.

**Never refuse on partial evidence.** If a shard is missing and the hits I
have score low, the missing shard might hold the answer. Saying "the papers
don't cover this" would be a lie, so the reply is "too slow, try again"
(outcome `shards_missing`). If the hits are good, I answer from them and mark
the trace partial.

**Open-loop load, measured from the scheduled arrival.** Real users don't
wait for the previous answer before asking. So arrivals follow a fixed
Poisson schedule, and latency counts from when a query *should* have arrived.
Otherwise a stalled sender hides its own delay (coordinated omission).

## Limits I'd mention

- Everything runs on one 4-core laptop, so shards, replicas and the client
  compete for the same CPU. That is why hedging raised the p95.
- Windows timers tick every 15.6 ms by default, so a 5 ms wait took 16 ms.
  The embedding service and the benches ask for a 1 ms tick. The hedging run
  happened before that fix, so its hedge delay could fire up to about one
  tick late.
- The hit text comes from a chunk store that each answer worker holds in
  memory. At real scale that's a document store or a key-value store.
- The batch window (5 ms) wasn't swept.

## Interview answer, short

"I shard the index by document with a stable hash, scatter each query to
all shards, and merge raw scores globally before RRF, using corpus-wide
BM25 statistics. That reproduces the single index exactly, 123 of 123.
Each shard has replicas: least-in-flight routing, fail-over, and hedging
after the p95 with a 5% budget, because unbudgeted hedging made latency worse.
A missing shard gives a partial answer, and the system never refuses on
partial evidence. Profiling first found BM25 scanning every chunk, and an
inverted index made it about 200 times faster with identical scores."
