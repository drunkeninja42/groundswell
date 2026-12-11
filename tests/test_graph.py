"""The LangGraph engine must behave exactly like the plain pipeline. Every branch
of the pipeline is a scenario in tests/scripted.py, run on a scripted model."""
import asyncio

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from groundswell import config, graph, pipeline
from groundswell.graph import build_graph, run_graph
from groundswell.llm import CallResult
from groundswell.pipeline import run_pipeline
from groundswell.service import Relay
from tests.scripted import (GOOD, QUESTION, SCENARIOS, Scenario, ScriptedRelay, failed, patch_search, reply,
                            run_engine, verdict)

ENGINES = {"plain": run_pipeline, "graph": run_graph}


@pytest.fixture(autouse=True)
def scripted_search(monkeypatch):
    patch_search(monkeypatch, pipeline, graph)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", SCENARIOS)
async def test_scenario(engine, name):
    scenario = SCENARIOS[name]
    status, _, trace = await run_engine(ENGINES[engine], scenario)
    assert status == scenario.status
    assert trace["outcome"] == scenario.outcome
    assert [c["purpose"] for c in trace["calls"]] == scenario.purposes


@pytest.mark.parametrize("name", SCENARIOS)
async def test_engines_agree(name):
    plain = await run_engine(run_pipeline, SCENARIOS[name])
    graphed = await run_engine(run_graph, SCENARIOS[name])
    assert plain[:2] == graphed[:2]   # status and the reply the person sees
    for key in ("outcome", "checks", "retrieval", "tool_retries"):
        assert plain[2].get(key) == graphed[2].get(key), key
    assert [c["purpose"] for c in plain[2]["calls"]] == [c["purpose"] for c in graphed[2]["calls"]]


@pytest.mark.parametrize("engine", ENGINES)
async def test_missing_shards_are_in_the_trace(engine):
    _, _, trace = await run_engine(ENGINES[engine], SCENARIOS["partial_answered"])
    assert trace["retrieval"]["missing_shards"] == [1]


async def test_concurrent_requests_keep_their_own_traces():
    def tagged(n):
        return Scenario([reply(f"The encoder has six identical layers [AIAYN-c1]. tag{n}"), verdict("pass")],
                        "ok", "answered", ["draft", "check"], call_delay_s=0.01)

    runs = await asyncio.gather(*(run_engine(run_graph, tagged(n)) for n in range(20)))
    for n, (status, _, trace) in enumerate(runs):
        assert status == "ok"
        assert len(trace["calls"]) == 2
        assert trace["checks"][0]["draft"].endswith(f"tag{n}")


class HangingRelay(ScriptedRelay):
    """The model never answers; like Relay.call, the call is logged even when cancelled."""

    async def call(self, model, purpose, messages, deadline, trace, max_tokens, reasoning_effort):
        try:
            await asyncio.Event().wait()
        finally:
            Relay.log_call(trace, CallResult(model=model, purpose=purpose, status="cancelled"))


@pytest.mark.parametrize("engine", ENGINES)
async def test_cancelling_mid_call_propagates_and_keeps_the_call(engine):
    scenario, trace = SCENARIOS["answered"], {"calls": []}
    task = asyncio.create_task(run_engine(ENGINES[engine], scenario, relay=HangingRelay(scenario), trace=trace))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [(c["purpose"], c["status"]) for c in trace["calls"]] == [("draft", "cancelled")]


# ---- conversation history (Task 4) ------------------------------------------------
REWRITTEN = "How many layers are in the decoder?"


def chat_relay(replies: list) -> ScriptedRelay:
    """One scripted relay serving several turns, with its own checkpointer like a Relay."""
    relay = ScriptedRelay(Scenario(replies, "ok", "answered", []))
    relay.chat_graph = build_graph(InMemorySaver())
    return relay


ANSWER_TURN = [reply(GOOD), verdict("pass")]


async def turn(relay, thread_id):
    return await run_engine(run_graph, relay.scenario, relay=relay, thread_id=thread_id)


async def test_a_follow_up_is_rewritten_with_the_history():
    relay = chat_relay(ANSWER_TURN + [reply(REWRITTEN)] + ANSWER_TURN)
    await turn(relay, "u1")
    _, _, trace = await turn(relay, "u1")
    assert [c["purpose"] for c in trace["calls"]] == ["contextualize", "draft", "check"]
    assert relay.questions_searched[-1] == REWRITTEN
    purpose, messages = relay.prompts[2]
    assert purpose == "contextualize" and QUESTION in messages[-1]["content"]


async def test_threads_do_not_share_history():
    relay = chat_relay(ANSWER_TURN + ANSWER_TURN)
    await turn(relay, "u1")
    _, _, trace = await turn(relay, "u2")
    assert [c["purpose"] for c in trace["calls"]] == ["draft", "check"]


async def test_history_keeps_only_the_last_turns():
    relay = chat_relay(ANSWER_TURN + 4 * ([reply(REWRITTEN)] + ANSWER_TURN))
    for _ in range(5):
        await turn(relay, "u1")
    saved = relay.chat_graph.get_state({"configurable": {"thread_id": "u1"}}).values
    assert len(saved["history"]) == config.HISTORY_TURNS


async def test_no_thread_id_saves_nothing():
    relay = chat_relay(ANSWER_TURN)
    await run_engine(run_graph, relay.scenario, relay=relay)
    assert list(relay.chat_graph.checkpointer.list(None)) == []


async def test_a_failed_rewrite_falls_back_to_the_question_as_asked():
    relay = chat_relay(ANSWER_TURN + [failed("timeout")] + ANSWER_TURN)
    await turn(relay, "u1")
    _, _, trace = await turn(relay, "u1")
    assert trace["outcome"] == "answered"
    assert relay.questions_searched[-1] == QUESTION


async def test_first_turn_matches_the_plain_engine():
    plain = await run_engine(run_pipeline, SCENARIOS["answered"])
    first = await turn(chat_relay(ANSWER_TURN), "u1")
    assert plain[:2] == first[:2]
    assert plain[2]["outcome"] == first[2]["outcome"]
