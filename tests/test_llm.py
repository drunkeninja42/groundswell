import asyncio
import json
import time

import httpx

from groundswell import config
from groundswell.limiter import ModelLimiter
from groundswell.llm import chat
from groundswell.utils import Deadline

MESSAGES = [{"role": "user", "content": "hi"}]


def sse(text: str) -> bytes:
    chunks = [
        {"choices": [{"delta": {"reasoning": "thinking"}}]},
        {"choices": [{"delta": {"content": text}}]},
        {"choices": [], "x_groq": {"usage": {"prompt_tokens": 12, "completion_tokens": 5}}},
    ]
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"


def client_with(responses):
    """A fake server that answers with the given responses in order."""
    queue = list(responses)

    def handler(request):
        return queue.pop(0)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_ok_call_reads_text_and_usage():
    client = client_with([httpx.Response(200, content=sse("hello"))])
    result = await chat(client, ModelLimiter(config.CHECK_MODEL), config.CHECK_MODEL, "check",
                        MESSAGES, 50, Deadline(10))
    assert result.status == "ok"
    assert result.text == "hello"
    assert (result.tokens_in, result.tokens_out) == (12, 5)
    assert result.first_token_ms is not None


async def test_429_longer_than_deadline_stops_without_waiting():
    client = client_with([httpx.Response(429, headers={"retry-after": "30"}, text="limit")])
    started = time.perf_counter()
    result = await chat(client, ModelLimiter(config.CHECK_MODEL), config.CHECK_MODEL, "check",
                        MESSAGES, 50, Deadline(5))
    assert result.status == "rate_limited"
    assert len(result.attempts) == 1
    assert time.perf_counter() - started < 1


async def test_server_error_is_retried_once():
    client = client_with([httpx.Response(500, text="boom"), httpx.Response(200, content=sse("ok"))])
    result = await chat(client, ModelLimiter(config.CHECK_MODEL), config.CHECK_MODEL, "check",
                        MESSAGES, 50, Deadline(10))
    assert result.status == "ok"
    assert result.retries == 1


async def test_very_long_retry_after_marks_day_exhausted():
    limiter = ModelLimiter(config.CHECK_MODEL)
    client = client_with([httpx.Response(429, headers={"retry-after": "5000"}, text="daily")])
    result = await chat(client, limiter, config.CHECK_MODEL, "check", MESSAGES, 50, Deadline(10))
    assert result.status == "rate_limited"
    assert not await limiter.day_left(10)


async def test_timed_out_call_still_charges_tokens():
    async def slow(request):
        await asyncio.sleep(2)
        return httpx.Response(200, content=sse("late"))

    client = httpx.AsyncClient(transport=httpx.MockTransport(slow))
    result = await chat(client, ModelLimiter(config.CHECK_MODEL), config.CHECK_MODEL, "check",
                        MESSAGES, 50, Deadline(0.3), retry_timeouts=False)
    assert result.status == "timeout"
    assert result.tokens_in > 0   # the provider still read the prompt
