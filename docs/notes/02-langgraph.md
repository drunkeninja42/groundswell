# Stage 2: porting the pipeline to LangGraph

## What I did

The request pipeline used to be one function: retrieve, decide, draft, check,
and a loop for one redraft, with early returns for every way a request can end.
I rebuilt it as a LangGraph graph in `groundswell/graph.py`. Each step is a
node, and each decision is an edge:

```
START -> [contextualize] -> retrieve -> draft -> check -> answer -> remember -> END
                               |          |  ^     |
                               |          |  +-----+  redraft
                               +----------+--------+--> refuse | stop -> remember
```

A node only reports what happened. When the request is decided, it sets
`outcome` ("answered", "refused_low_score", "draft_timeout"...). The edges
read `outcome` and pick the next node. `answer`, `refuse` and `stop` turn the
outcome into the reply the person sees. The plain pipeline is still in the
repo, and `Relay(engine="plain" | "graph")` picks one.

## The numbers

From `results/eval/report.md` (generated, never typed):

- **Parity: 0 of 90 runs differ.** The 18 hand-written questions, 5 seeds
  each, against the stand-in, covering 6 outcomes. Status, reply, outcome,
  every model call and its tokens were identical.
- **Framework cost: about 5.3 ms per request at p50** for a straight answer,
  and 7.9 ms with a redraft (n = 500 each). That's with an instant fake model,
  so it is the orchestration alone. A real request spends 3 to 5 seconds on
  Groq, so the graph costs well under 1% of it.

## Decisions I can defend

**Parity by identical model replies, not by comparing grades.** Two real
runs of the same engine already differ, because the model samples. So
"both engines got 15/18 correct" proves little and would cost about 130K
tokens. Instead, both engines ran on the same scripted replies (13
hand-built scenarios, one for every branch) and on the same seeded stand-in.
Then any difference can only come from the control flow.

**The bug the parity run found.** The first parity run said 90 of 90
differed. The engines were fine. LangGraph creates ids for its runs with
Python's global `random`, and the stand-in used the same global generator
to decide failures, so the graph shifted the stand-in's dice. The stand-in now
has its own generator. Lesson: shared global state across libraries breaks
reproducibility silently.

**State vs context.** The state holds data that belongs to the conversation:
the question, the hits, the draft, the history. The relay, the deadline and
the trace go in the run context instead. The checkpointer saves the state,
and a deadline or a trace must never be saved or leak into another request.

**Two compiled graphs.** One-off requests use a graph with no checkpointer,
shared by everyone. Conversations (a `thread_id`) use a graph with a
checkpointer that keeps each thread's last 3 turns. If every one-off request
got a thread, memory would fill up under load.

**Conversation history.** On a follow-up like "and the decoder?", a
`contextualize` node asks the small model to rewrite it into a question that
stands on its own. Retrieval needs that, because "and the decoder?" matches
nothing. If the rewrite fails, the request goes on with the question as
asked: a failed rewrite is not a failed request.

**What stayed custom.** The token-bucket limiter and the citation check.
LangChain's rate limiter counts requests, not tokens across two models, and
the citation check is our core safety rule.

**Admission stays outside the graph.** Deciding to decline, go lean, or
send passages only happens before any work starts, so it stays in `Relay`.
The graph starts after admission and receives the level.

## Limits I'd mention

- The checkpointer is in memory, so it lives in one process. In stage 4,
  with several workers, a user's next turn can land on another worker, so
  checkpoints move to a shared store (Redis).
- `InMemorySaver` keeps every checkpoint of a thread (several per turn), not just
  the latest. The history in the state stays at 3 turns, but the store behind it
  grows. Stage 4's Redis store gets a time-to-live per thread.
- The stand-in can't really rewrite questions; it returns the follow-up as
  asked. The rewrite's quality is only tested on real Groq.

## Interview answer, short

"I ported the pipeline to a LangGraph state graph: the nodes report
outcomes, and the edges route on them. I proved parity by running both
engines on identical model behaviour: 0 of 90 runs differed across 6
outcomes. The framework costs about 5 ms per request against seconds of
model time. The graph's real value was making the redraft loop and every exit
explicit and testable, and adding checkpointed conversations. The limiter
and the citation check stayed custom because the framework's versions don't
fit a token budget shared by two models."
