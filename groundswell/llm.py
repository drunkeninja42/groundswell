"""Calls one model on an OpenAI-compatible endpoint (Groq or our stand-in), with retries.

Retry rules (design §6.2):
  429      -> wait retry-after and try again ONLY if that still fits the deadline.
              A very long retry-after means the daily budget is gone: stop.
  timeout  -> try once more if allowed and time is left.
  5xx/conn -> try once more after a short jittered pause.
At most config.MAX_ATTEMPTS tries per call.
"""
import asyncio
import json
import random
import time
from dataclasses import dataclass, field

import httpx

from groundswell import config
from groundswell.utils import Deadline, estimate_tokens

LONG_RETRY_AFTER_S = 60   # anything longer is a daily limit, not a per-minute one


@dataclass
class CallResult:
    model: str
    purpose: str
    status: str = "ok"            # ok | rate_limited | timeout | error
    text: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    reasoning_tokens: int = 0
    first_reasoning_ms: float | None = None
    first_token_ms: float | None = None   # first ANSWER token, reasoning doesn't count
    ms: float = 0.0
    retry_after: float | None = None
    attempts: list = field(default_factory=list)   # one dict per try, for the trace
    headers: dict = field(default_factory=dict)

    @property
    def retries(self) -> int:
        return max(0, len(self.attempts) - 1)


def charge_estimate(result: CallResult, body: dict):
    """No usage from the server (call timed out, was cancelled, or usage wasn't sent).
    The provider still did the work, so count an estimate: the prompt + the text received."""
    result.tokens_in += estimate_tokens(json.dumps(body["messages"]))
    result.tokens_out += estimate_tokens(result.text)
    result.attempts[-1]["usage_estimated"] = True


async def one_attempt(client, model, body, result: CallResult, timeout_s: float) -> str:
    """Send one streamed request. Fills `result` and returns this attempt's status."""
    started = time.perf_counter()
    url = f"{config.BASE_URL}/chat/completions"
    headers = {"Authorization": f"Bearer {config.API_KEY}"} if config.API_KEY else {}   # stand-in needs no key

    async def stream():
        async with client.stream("POST", url, json=body, headers=headers) as resp:
            result.headers = dict(resp.headers)
            if resp.status_code == 429:
                result.retry_after = float(resp.headers.get("retry-after", 1))
                result.attempts[-1]["body"] = (await resp.aread()).decode()[:300]
                return "rate_limited"
            if resp.status_code != 200:
                result.attempts[-1]["body"] = (await resp.aread()).decode()[:300]
                return "error"

            usage = None
            async for line in resp.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                usage = chunk.get("x_groq", {}).get("usage") or chunk.get("usage") or usage
                if not chunk.get("choices"):
                    continue
                delta = chunk["choices"][0].get("delta", {})
                elapsed = (time.perf_counter() - started) * 1000
                if delta.get("reasoning") and result.first_reasoning_ms is None:
                    result.first_reasoning_ms = elapsed
                if delta.get("content"):
                    if result.first_token_ms is None:
                        result.first_token_ms = elapsed
                    result.text += delta["content"]

            # Real usage if the server sent it, otherwise an estimate (flagged in the trace).
            if usage:
                result.tokens_in += usage.get("prompt_tokens", 0)
                result.tokens_out += usage.get("completion_tokens", 0)
                details = usage.get("completion_tokens_details") or {}
                result.reasoning_tokens += details.get("reasoning_tokens", 0)
            else:
                charge_estimate(result, body)
            return "ok"

    try:
        status = await asyncio.wait_for(stream(), timeout_s)
    except (TimeoutError, httpx.TimeoutException):
        charge_estimate(result, body)   # a slow call still costs tokens — that's what makes retries expensive
        status = "timeout"
    except asyncio.CancelledError:      # the person gave up mid-call
        charge_estimate(result, body)
        result.status = "cancelled"
        result.attempts[-1].update(status="cancelled", ms=round((time.perf_counter() - started) * 1000))
        raise
    except httpx.TransportError as e:   # connection refused / dropped
        result.attempts[-1]["body"] = repr(e)[:300]
        status = "error"
    result.attempts[-1].update(status=status, ms=round((time.perf_counter() - started) * 1000))
    return status


async def chat(client: httpx.AsyncClient, limiter, model: str, purpose: str, messages: list,
               max_tokens: int, deadline: Deadline, reasoning_effort: str = "low",
               retry_timeouts: bool = True, max_attempts: int = config.MAX_ATTEMPTS,
               result: CallResult | None = None) -> CallResult:
    """`result` can be passed in so the caller still sees partial usage if this call is cancelled."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "reasoning_effort": reasoning_effort,
    }
    result = result or CallResult(model=model, purpose=purpose)
    started = time.perf_counter()

    for attempt in range(1, max_attempts + 1):
        result.text, result.first_token_ms, result.first_reasoning_ms = "", None, None
        result.attempts.append({"attempt": attempt})
        timeout_s = min(config.CALL_TIMEOUT_S, max(deadline.left(), 0.1))
        status = await one_attempt(client, model, body, result, timeout_s)
        await limiter.sync_from_headers(result.headers)
        result.status = status

        if status == "ok":
            break
        last_try = attempt == max_attempts
        if status == "rate_limited":
            if result.retry_after > LONG_RETRY_AFTER_S:
                await limiter.mark_day_exhausted(result.retry_after)   # daily budget gone: never retry
                break
            if last_try or result.retry_after >= deadline.left():
                break   # waiting would outlast the person's patience
            await asyncio.sleep(result.retry_after)
        elif status == "timeout":
            if last_try or not retry_timeouts or deadline.left() <= 0:
                break
        else:   # error
            pause = config.RETRY_BACKOFF_S * (1 + random.random())
            if last_try or pause >= deadline.left():
                break
            await asyncio.sleep(pause)

    await limiter.record_usage(result.tokens_in + result.tokens_out)
    result.ms = (time.perf_counter() - started) * 1000
    return result
