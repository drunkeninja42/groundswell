"""The request pipeline as a LangGraph graph (stage 2).

Same steps and the same outcomes as pipeline.py. The difference is where the
decisions live: the plain pipeline decides inside one function with a loop and
early returns; here each step is a node, and every decision is an edge you can
see, draw and test on its own.

  START -> [contextualize] -> retrieve -> draft -> check -> answer -> remember -> END
                                 |          |  ^     |
                                 |          |  +-----+  redraft (fixable, a round left)
                                 +----------+--------+--> refuse | stop -> remember

contextualize runs only in a conversation with history: it rewrites a follow-up
("and the decoder?") into a question that stands on its own, so retrieval can find it.
remember saves the turn in the conversation's history (checkpointed graph only).

A node only reports what happened (it sets `outcome` when the request is
decided). The edges read `outcome` and pick the next node. `answer`, `refuse`
and `stop` turn the outcome into the reply the person sees.

Per-request objects (the relay, the deadline, the trace) travel in the run
context, never in the state: the state is what a checkpointer saves, and a
deadline or a trace must never be saved or shared between requests.
"""
import asyncio
from dataclasses import dataclass
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from groundswell import config
from groundswell.checks import clean_dashes, render_citations
from groundswell.pipeline import FIXABLE, REFUSAL, TOO_SLOW, UNVERIFIED, check_answer
from groundswell.prompts import NOT_IN_PAPERS, contextualize_messages, draft_messages
from groundswell.retrieve import Retriever, search_papers
from groundswell.utils import Deadline


class GraphState(TypedDict, total=False):
    history: list[dict]      # past turns of this conversation: the only key kept between turns
    question: str            # as asked
    standalone: str          # as searched and answered: the question, or its rewrite
    setting: str
    level: str               # full allows one redraft, lean none
    hits: list[dict]
    round: int
    feedback: str | None     # the checker's problem, given to the redraft
    answer: str
    outcome: str | None      # set once the request is decided; the edges route on it
    status: str
    reply: str


@dataclass
class RunContext:
    relay: object
    deadline: Deadline
    trace: dict


# ---- nodes ---------------------------------------------------------------------
async def contextualize(state: GraphState, runtime: Runtime[RunContext]) -> dict:
    relay, deadline, trace = runtime.context.relay, runtime.context.deadline, runtime.context.trace
    result = await relay.call(config.CHECK_MODEL, "contextualize",
                              contextualize_messages(state["question"], state["history"]), deadline, trace,
                              config.CONTEXTUALIZE_MAX_TOKENS, config.CHECK_REASONING)
    # A failed rewrite is not a failed request: search with the question as asked.
    standalone = result.text.strip() if result.status == "ok" and result.text.strip() else state["question"]
    trace["standalone_question"] = standalone
    return {"standalone": standalone}


async def retrieve(state: GraphState, runtime: Runtime[RunContext]) -> dict:
    relay, trace, setting = runtime.context.relay, runtime.context.trace, state["setting"]
    try:
        hits, tool_ms, tool_attempts, missing = await search_papers(
            relay.retriever, state["standalone"], setting, delay_s=relay.search_delay_s)
    except TimeoutError:
        return {"outcome": "tool_timeout", "status": "error"}
    top = Retriever.top_score(hits, setting)
    threshold = config.MIN_RERANK if config.SETTINGS[setting]["rerank"] else config.MIN_COSINE
    trace["retrieval"] = {
        "setting": setting, "tool_ms": round(tool_ms), "tool_attempts": tool_attempts,
        "top_score": top, "threshold": threshold, "missing_shards": missing,
        "hits": [{k: h[k] for k in ("id", "bm25_rank", "cosine", "rerank")} for h in hits],
    }
    trace["tool_retries"] = tool_attempts - 1
    if top < threshold:   # nothing relevant enough: refuse without spending tokens
        if missing:   # a shard that did not answer may hold it: "not covered" could be false
            return {"hits": hits, "outcome": "shards_missing", "status": "error"}
        return {"hits": hits, "outcome": "refused_low_score"}
    return {"hits": hits}


async def draft(state: GraphState, runtime: Runtime[RunContext]) -> dict:
    relay, deadline, trace = runtime.context.relay, runtime.context.deadline, runtime.context.trace
    needed_s = config.STEP_P90_S["draft"] + config.STEP_P90_S["check"]
    if state["round"] == 1 and deadline.left() < needed_s:
        return {"outcome": "deadline_stop", "status": "timeout"}
    if state["round"] == 2:
        if deadline.left() < needed_s:
            return {"outcome": "refused_failed_check"}   # no time for a second try: refuse honestly
        wait = await relay.reserve_redraft(trace)
        if wait + needed_s > deadline.left():
            return {"outcome": "refused_failed_check"}
        await asyncio.sleep(wait)

    feedback = state.get("feedback")
    result = await relay.call(config.DRAFT_MODEL, "redraft" if feedback else "draft",
                              draft_messages(state["standalone"], state["hits"], feedback), deadline, trace,
                              config.DRAFT_MAX_TOKENS, config.DRAFT_REASONING)
    if result.status != "ok":
        return {"outcome": f"draft_{result.status}", "status": result.status}
    answer = clean_dashes(result.text.strip())   # gpt-oss writes ids with typographic dashes
    if NOT_IN_PAPERS in answer:
        return {"outcome": "refused_not_in_papers"}   # refusing is the safe side: skip the check
    return {"answer": answer}


async def check(state: GraphState, runtime: Runtime[RunContext]) -> dict:
    relay, deadline, trace = runtime.context.relay, runtime.context.deadline, runtime.context.trace
    verdict = await check_answer(relay, state["standalone"], state["answer"], state["hits"], deadline, trace)
    trace.setdefault("checks", []).append({"round": state["round"], "draft": state["answer"], **verdict})
    if verdict["verdict"] == "pass":
        return {"outcome": "answered" if state["round"] == 1 else "answered_after_redraft"}
    if verdict["verdict"] == "call_failed":
        return {"outcome": "check_unavailable", "status": verdict["status"]}   # never ship unchecked
    if verdict["verdict"] in FIXABLE and state["round"] < allowed_rounds(state):
        return {"feedback": verdict["problem"], "round": state["round"] + 1}
    return {"outcome": "refused_failed_check"}


def answer(state: GraphState, runtime: Runtime[RunContext]) -> dict:
    runtime.context.trace["outcome"] = state["outcome"]
    return {"status": "ok", "reply": render_citations(state["answer"], state["hits"])}


def refuse(state: GraphState, runtime: Runtime[RunContext]) -> dict:
    runtime.context.trace["outcome"] = state["outcome"]
    failed_check = state["outcome"] == "refused_failed_check"
    return {"status": "ok", "reply": UNVERIFIED if failed_check else REFUSAL}


def stop(state: GraphState, runtime: Runtime[RunContext]) -> dict:
    runtime.context.trace["outcome"] = state["outcome"]
    return {"reply": TOO_SLOW}


def remember(state: GraphState) -> dict:
    """Keep the turn for follow-ups. Failed turns (too slow, errors) are left out:
    they carry nothing a follow-up could refer to."""
    if state["status"] != "ok":
        return {}
    turns = state.get("history", []) + [{"question": state["question"], "reply": state["reply"]}]
    return {"history": turns[-config.HISTORY_TURNS:]}


# ---- edges -----------------------------------------------------------------------
def allowed_rounds(state: GraphState) -> int:
    return 2 if state["level"] == "full" else 1


def decided(state: GraphState, otherwise: str) -> str:
    """Where a decided request goes; `otherwise` when the step left it open."""
    outcome = state.get("outcome")
    if outcome is None:
        return otherwise
    if outcome.startswith("answered"):
        return "answer"
    if outcome.startswith("refused"):
        return "refuse"
    return "stop"


def build_graph(checkpointer=None):
    builder = StateGraph(GraphState, context_schema=RunContext)
    for node in (contextualize, retrieve, draft, check, answer, refuse, stop, remember):
        builder.add_node(node.__name__, node)
    builder.add_conditional_edges(START, lambda s: "contextualize" if s.get("history") else "retrieve",
                                  ["contextualize", "retrieve"])
    builder.add_edge("contextualize", "retrieve")
    builder.add_conditional_edges("retrieve", lambda s: decided(s, "draft"), ["draft", "refuse", "stop"])
    builder.add_conditional_edges("draft", lambda s: decided(s, "check"), ["check", "refuse", "stop"])
    builder.add_conditional_edges("check", lambda s: decided(s, "draft"), ["draft", "answer", "refuse", "stop"])
    for node in ("answer", "refuse", "stop"):
        builder.add_edge(node, "remember")
    builder.add_edge("remember", END)
    return builder.compile(checkpointer=checkpointer)


def build_chat_graph():
    """The graph for conversations: a checkpointer saves each thread's state between
    turns. In memory, so it lives in one process; stage 4's several workers need a
    shared store (Redis) instead."""
    return build_graph(InMemorySaver())


# No checkpointer: nothing is saved, so one compiled graph is shared by every
# one-off request. Giving each of them a thread would fill memory under load.
STATELESS_GRAPH = build_graph()


async def run_graph(relay, question: str, setting: str, level: str, deadline, trace: dict,
                    thread_id: str | None = None):
    """Same signature and return as pipeline.run_pipeline: (status, reply), plus an
    optional conversation thread. Every per-turn key is reset here; only `history`
    carries over from the thread's saved state."""
    start = {"question": question, "standalone": question, "setting": setting, "level": level,
             "round": 1, "feedback": None, "outcome": None, "hits": [], "answer": "", "status": None, "reply": ""}
    graph = relay.chat_graph if thread_id else STATELESS_GRAPH
    run_config = {"configurable": {"thread_id": thread_id}} if thread_id else None
    final = await graph.ainvoke(start, run_config, context=RunContext(relay, deadline, trace))
    return final["status"], final["reply"]
