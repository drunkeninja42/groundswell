# Stage 4b: the distributed service

## What I did

One process answering everything has three problems once you run more than one:
each copy keeps its own token budget, its own cache and its own idea of which
index is live. So I moved the shared state into Redis and put a queue between
taking a request and answering it:

```
person -> API worker (stateless)
            cache hit? -> answer now
            user over their cap? -> 429
            queue full? -> 503 + Retry-After
            else -> Redis Stream (work queue) -> answer worker (Relay: limiter, breaker, graph, shards)
                                                      reply stored once -> API worker -> person
```

- **One token budget for every worker.** The bucket's level lives in Redis,
  and refill + take happen in one Lua script (`groundswell/shared_limiter.py`).
  Redis runs a script start to finish with nothing in between, so two workers
  can't read the same level and both spend it. The script returns the wait as a
  string, because Redis turns a Lua number into an integer (0.25 s would become 0).
- **A work queue, not direct calls.** API workers `XADD` jobs to a Redis
  Stream; answer workers read them through a consumer group, so each job goes to
  one worker (`groundswell/work_queue.py`). A job stays pending until the worker
  acknowledges it. If the worker dies, another one claims it after 30 s idle and
  runs it again: at-least-once delivery.
- **One reply even when a job runs twice.** The reply is stored with
  `SET NX`, and only the run that stored it pushes it to the waiting API worker.
  Store, push and acknowledge are one Lua script, so a crash can't land between
  them.
- **Poison jobs.** A job that crashes every worker that takes it is answered
  with an error after 3 deliveries instead of bouncing forever.
- **Backpressure.** The queue is bounded. When it's full, the API answers 503
  with a retry time at once, instead of letting waits grow without limit.
- **Fairness.** Each user can have 3 requests in flight. The count is a sorted
  set of request ids scored by start time, so a request lost with a dead API
  worker frees its slot after 2 minutes instead of locking the user out.
- **Circuit breaker.** After 5 model calls in a row fail, the worker stops
  calling for 10 s and gives the passages-only reply straight away
  (`groundswell/breaker.py`). Then one trial call decides: success closes it,
  failure opens it again. A 429 doesn't count: that's our pacing, not the
  service failing.
- **Cache.** Exact match on the normalised question (case, spacing and end
  punctuation only; any word could change the meaning). The key includes the
  retrieval setting and the index version.
- **Index versions.** A new index loads beside the old one, its shard list is
  written to Redis, and then one key flips. Every job reads the version when it
  starts, so new jobs move to the new shards while running ones finish on the
  old. Old cached answers stop matching at the same moment.
- **Queue time counts.** The job carries its arrival time, and the deadline
  starts from there. A job that waited out its deadline in the queue is
  declined without spending tokens.

## The numbers

From `results/eval/report.md` ("The distributed service"), generated from
`results/service/`:

- **The shared budget holds.** 3 processes took tokens as fast as allowed for
  20 s from a budget of 600 per minute, which allows 720 in that time. With one
  bucket per process they got 2,130 (2.96x the budget) on both servers. With
  one bucket in Redis they got 720 (1.00x) on real Redis and 710 (0.99x) on the
  fake server.
- **What a Redis call costs here.** On real Redis 8.12.1: PING p50 0.18 ms,
  p99 0.51 ms; one bucket take (Lua) p50 0.26 ms, p99 0.39 ms; n = 1,000 each.
  The fake server was about twice as slow at p50 (0.36 and 0.61 ms), as
  expected from a server written in Python.
- **A claim time shorter than a job runs the job again while it's still
  running.** While writing the tests: with a 100 ms claim time, one 0.5 s job
  ran 3 times (other loops thought it was abandoned). That's why the claim time
  is 30 s, above the longest deadline, and a test pins that rule.

## Decisions I can defend

- **Redis Stream over a Redis list.** A list pop removes the job, so a worker
  that dies holding it loses it. A stream keeps it pending until it's
  acknowledged and lets another worker claim it. Kafka or SQS would do the same
  at bigger scale; Redis was already there for the limiter.
- **At-least-once plus idempotent replies, not exactly-once.** Exactly-once
  delivery across a crash isn't possible without the work itself being
  idempotent, so I made the effect idempotent (`SET NX` on the reply). The cost
  is real: a re-run spends model tokens a second time.
- **The clock comes from the caller, not Redis `TIME`.** It makes the script
  testable with a hand-moved clock. Workers on one machine share a clock; across
  machines NTP keeps them within milliseconds, small against a 60 s window.
- **A breaker per process, not one in Redis.** Each worker judges the service
  from its own calls, which is the common choice. A shared breaker reacts faster
  but couples every worker to one key.
- **Fairness as an in-flight cap, not a per-user token rate.** The queue is
  what a heavy user can fill. A per-user token share is the next step if one
  user's questions are much more expensive than others'.
- **Replies come back whole.** The worker pushes the finished reply to a list
  for that request. Streaming tokens back would need a Redis Stream or pub/sub
  per request.

## Limits I'd mention

- The tests run on fakeredis inside the test process; the measurements ran on
  both the fake server and a real Redis 8.12.1. That Redis is a community
  Windows build (redis-windows, MSYS2), because Redis doesn't ship for Windows
  and the Memurai installer failed on this laptop. It runs the real Redis code,
  so behaviour matches; its speed is likely a little below Redis on Linux.
- One admission now costs about 12 to 16 Redis round trips (wait and take on
  two buckets for two models, plus daily checks). At ~0.3 ms each it's fine; if
  it binds, the fix is one script that does a whole admission.
- A dead worker's job waits 30 s before it's claimed, which is past the
  person's deadline. So reclaimed jobs mostly answer people who've already
  left. A heartbeat (the worker re-claims its own job every few seconds) would
  allow a short claim time; I'd add it for jobs with no deadline.
- `QUEUE_LIMIT`, the per-user cap, the breaker numbers and the retry time are
  provisional. 4c sets the queue limit from measured worker throughput (Little's
  law: limit = throughput x the longest wait worth queueing for).
- No multi-process run of the whole path yet (API + workers + shards + stand-in):
  with ~830 MB free, that's 4c's first step.

## Interview answer, short

"Workers are stateless and everything shared lives in Redis: the token bucket
(one Lua script, so concurrent takes can't double-spend), the cache keyed by
index version, and the version key itself. Requests go through a Redis Stream
with a consumer group: a dead worker's job is claimed by another, and the reply
is stored with SET NX so a second run is harmless. I measured the budget with 3
real processes: private buckets got 2.96x the budget, the shared one 0.99x. The
queue is bounded and answers 503 with a retry time; each user has an in-flight
cap; a circuit breaker turns an outage into fast passages-only replies."
