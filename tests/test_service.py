"""End-to-end: the Relay talking to the stand-in in-process (no network, no Groq)."""
import asyncio

import httpx
import pytest

from groundswell import config
from groundswell import service
from groundswell.service import Relay
from groundswell.retrieve import Retriever
from groundswell.utils import read_jsonl
from standin import server

QUESTION = "What is the ratio loss in dynamic chunking?"


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


@pytest.fixture(params=config.ENGINES)
def relay(request, retriever, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "BASE_URL", "http://standin/openai/v1")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    server.STATE.clear()
    server.KNOBS.update(tpm=8_000, rpm=30, tpd=200_000, rpd=1_000, error_rate=0.0, hang_rate=0.0,
                        slow_rate=0.0, check_fail_rate=0.0, not_in_papers_rate=0.0)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app))
    return Relay(retriever, client, scenario="test", source="stand-in", engine=request.param)


async def test_answer_is_checked_cited_and_recorded(relay):
    row = await relay.handle(QUESTION, question_id="q1")
    assert row["status"] == "ok"
    assert row["retrieval_setting"] == config.DEFAULT_SETTING
    assert int(row["tokens_in"]) > 0
    trace = read_jsonl(relay.recorder.traces_path)[-1]
    assert trace["outcome"] == "answered"
    assert [c["purpose"] for c in trace["calls"]] == ["draft", "check"]
    assert "Dynamic Chunking" in trace["reply"]   # citation rendered as a paper name


async def test_network_reply_carries_level_and_queued_ms(relay):
    row = await relay.handle(QUESTION, question_id="q1", queued_s=0.25)
    assert row["level"] in {"full", "passages", "declined", "provider_down"}
    assert row["queued_ms"] == 250


async def test_unrelated_question_is_refused_without_tokens(relay):
    row = await relay.handle("What is the capital of France?")
    assert row["status"] == "ok"
    assert row["tokens_in"] == 0
    assert read_jsonl(relay.recorder.traces_path)[-1]["outcome"] == "refused_low_score"


async def test_full_bucket_means_fast_decline(relay):
    relay.limiters[config.DRAFT_MODEL].tokens.take(50_000)   # deep debt: minutes of waiting
    row = await relay.handle(QUESTION)
    assert row["status"] == "rate_limited"
    assert int(row["total_ms"]) < 1000


async def test_person_giving_up_is_recorded_as_timeout(relay):
    server.KNOBS["slow_rate"], server.KNOBS["slow_factor"] = 1.0, 50.0   # every call very slow
    task = asyncio.create_task(relay.handle(QUESTION))
    await asyncio.sleep(1.5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    trace = read_jsonl(relay.recorder.traces_path)[-1]
    assert trace["outcome"] == "gave_up"
    row_line = relay.recorder.csv_path.read_text().splitlines()[-1]
    assert ",timeout," in row_line


async def test_daily_budget_gone_gives_passages(relay):
    await relay.limiters[config.DRAFT_MODEL].mark_day_exhausted(3600)
    row = await relay.handle(QUESTION)
    assert row["status"] == "rate_limited"
    assert row["retrieval_setting"] == "passages"
    assert "quoted exactly" in read_jsonl(relay.recorder.traces_path)[-1]["reply"]


async def test_crash_is_logged_as_error_not_timeout(relay, monkeypatch):
    async def boom(*args, **kwargs):
        raise ValueError("bug")

    monkeypatch.setitem(service.RUNNERS, relay.engine, boom)
    with pytest.raises(ValueError):
        await relay.handle(QUESTION)
    assert ",error," in relay.recorder.csv_path.read_text().splitlines()[-1]


def test_an_unknown_engine_is_refused(retriever):
    with pytest.raises(ValueError):
        Relay(retriever, None, scenario="test", source="stand-in", engine="graphs")


async def test_a_conversation_carries_history_on_the_graph_engine(relay):
    if relay.engine == "plain":
        with pytest.raises(ValueError):   # the plain pipeline keeps no history
            await relay.handle(QUESTION, thread_id="u1")
        return
    first = await relay.handle(QUESTION, thread_id="u1")
    # Only answered turns are remembered; say why if the first one wasn't (seen once in a full run).
    first_trace = read_jsonl(relay.recorder.traces_path)[-1]
    assert first["status"] == "ok", {k: first_trace.get(k) for k in ("outcome", "level", "admission", "calls")}
    await relay.handle("And how is it computed?", thread_id="u1")
    trace = read_jsonl(relay.recorder.traces_path)[-1]
    assert trace["thread_id"] == "u1"
    assert trace["calls"][0]["purpose"] == "contextualize"


async def test_a_failing_model_service_trips_the_breaker(relay):
    from groundswell.breaker import CircuitBreaker
    relay.breaker = CircuitBreaker(failures_to_open=2, open_s=30)
    server.KNOBS["error_rate"] = 1.0   # every model call fails with a 500
    for _ in range(2):
        await relay.handle(QUESTION)
    assert relay.breaker.state == "open"
    row = await relay.handle(QUESTION)
    trace = read_jsonl(relay.recorder.traces_path)[-1]
    assert trace["outcome"] == "provider_down"
    assert trace["calls"] == []   # no call to a service we know is down
    assert row["retrieval_setting"] == "passages"
    assert "quoted exactly" in trace["reply"] and "30 seconds" in trace["reply"]


async def test_a_429_is_not_a_breaker_failure(relay):
    from groundswell.breaker import CircuitBreaker
    relay.breaker = CircuitBreaker(failures_to_open=1, open_s=30)
    server.KNOBS["tpm"] = 10   # the stand-in rejects every call with a 429
    await relay.handle(QUESTION)
    assert relay.breaker.state == "closed"
