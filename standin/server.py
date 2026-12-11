"""Stand-in model service: looks like Groq from the outside, but every behaviour is a knob.

It can be slow, fail, hang, succeed slowly, refuse with a 429 when a limit is reached,
get slower as more requests are in flight, and stream its reply a piece at a time.
Latency and output sizes are resampled from what we measured on real Groq
(standin/calibration.json), so it behaves like the real service, not like a guess.

Run:  python -m standin.server --port 8100 [--knobs '{"tpm": 4000}']
Change knobs mid-run:  POST /admin/knobs  {"tpm": 4000}
"""
import argparse
import asyncio
import json
import random
import re
import time
import math
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from groundswell.checks import ID_PATTERN
from groundswell.prompts import CHECK_SYSTEM, CONTEXTUALIZE_SYSTEM, DRAFT_SYSTEM, NOT_IN_PAPERS
from groundswell.utils import estimate_tokens

# The stand-in's own dice. Other libraries draw from the global `random` too (LangGraph
# does, for its ids), which would shift a shared generator: seeding RNG alone makes a run
# repeatable, whatever else runs in the process.
RNG = random.Random()

CALIBRATION = json.loads((Path(__file__).parent / "calibration.json").read_text())

KNOBS = {
    "rpm": 30, "tpm": 8_000, "rpd": 1_000, "tpd": 200_000,   # same shape as Groq's limits
    "day_s": 86_400,               # length of a "day" (shortened for the budget-exhausted run)
    "error_rate": 0.0,             # fail fast with a 500
    "hang_rate": 0.0,              # never answer (until hang_s)
    "hang_s": 60,
    "slow_rate": 0.0,              # succeed, but slow_factor times slower
    "slow_factor": 4.0,
    "slowdown_per_inflight": 0.03, # each extra request in flight adds 3% latency
    "check_fail_rate": 0.15,       # how often the claim check says "unsupported" (from the eval)
    "not_in_papers_rate": 0.1,     # how often a draft says NOT_IN_PAPERS (from the eval)
}
KNOBS.update(CALIBRATION.get("knobs", {}))   # measured rates written by bench/calibrate.py

app = FastAPI()


class Usage:
    """One Groq-style limit: usage drains away continuously at limit/period per second.

    The probe showed Groq works exactly like this: after a 429,
    retry-after = (used + requested - limit) / (limit / 60 s), and reset-tokens = used / rate.
    """

    def __init__(self, limit_knob: str, period_s_knob: str | None = None):
        self.limit_knob, self.period_s_knob = limit_knob, period_s_knob
        self.used = 0.0
        self.updated = time.monotonic()

    @property
    def limit(self):
        return KNOBS[self.limit_knob]

    @property
    def rate(self):   # per second
        period = KNOBS[self.period_s_knob] if self.period_s_knob else 60
        return self.limit / period

    def drain(self):
        now = time.monotonic()
        self.used = max(0.0, self.used - (now - self.updated) * self.rate)
        self.updated = now

    def wait_needed(self, amount):
        """Seconds until `amount` fits; 0 if it fits now."""
        self.drain()
        return max(0.0, (self.used + amount - self.limit) / self.rate)


class ModelState:
    """The four limits Groq applies per model."""

    def __init__(self):
        self.tpm = Usage("tpm")
        self.rpm = Usage("rpm")
        self.tpd = Usage("tpd", "day_s")
        self.rpd = Usage("rpd", "day_s")

    def check(self, tokens):
        """(limit name, used, retry-after s) for the first limit this request breaks, else None.
        Daily limits first: if the day is gone, waiting a minute won't help."""
        for name, usage, amount in (("tokens per day (TPD)", self.tpd, tokens),
                                    ("requests per day (RPD)", self.rpd, 1),
                                    ("requests per minute (RPM)", self.rpm, 1),
                                    ("tokens per minute (TPM)", self.tpm, tokens)):
            wait = usage.wait_needed(amount)
            if wait > 0:
                return name, usage, wait
        return None

    def charge(self, tokens):
        for usage, amount in ((self.tpm, tokens), (self.tpd, tokens), (self.rpm, 1), (self.rpd, 1)):
            usage.used += amount


STATE: dict[str, ModelState] = {}
IN_FLIGHT = {"count": 0}


def rate_headers(state: ModelState):
    # Like Groq: "requests" headers are per DAY, "tokens" headers are per MINUTE.
    state.rpd.drain()
    state.tpm.drain()
    return {
        "x-ratelimit-limit-requests": str(KNOBS["rpd"]),
        "x-ratelimit-remaining-requests": str(max(0, int(KNOBS["rpd"] - state.rpd.used))),
        "x-ratelimit-reset-requests": f"{state.rpd.used / state.rpd.rate:.2f}s",
        "x-ratelimit-limit-tokens": str(KNOBS["tpm"]),
        "x-ratelimit-remaining-tokens": str(max(0, int(KNOBS["tpm"] - state.tpm.used))),
        "x-ratelimit-reset-tokens": f"{state.tpm.used / state.tpm.rate:.2f}s",
    }


def purpose_of(messages):
    system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
    if system == DRAFT_SYSTEM:
        return "draft"
    if system == CHECK_SYSTEM:
        return "check"
    if system == CONTEXTUALIZE_SYSTEM:
        return "contextualize"
    return "other"


def fake_answer(purpose, messages):
    """The stand-in can't write real answers: it stitches passages so the checks still run."""
    if purpose == "check":
        if RNG.random() < KNOBS["check_fail_rate"]:
            return json.dumps({"verdict": "unsupported", "problem": "stand-in simulated failure"})
        return json.dumps({"verdict": "pass", "problem": ""})
    if purpose == "contextualize":   # can't rewrite: returns the follow-up as asked
        return messages[-1]["content"].rsplit("Follow-up question: ", 1)[-1]
    if purpose == "draft":
        if RNG.random() < KNOBS["not_in_papers_rate"]:
            return NOT_IN_PAPERS
        user = messages[-1]["content"]
        passages = re.findall(rf"\[({ID_PATTERN.pattern})\] \(.*?\)\n(.+?)(?:\n\n|$)", user, re.DOTALL)
        sentences = [f"{text.split('. ')[0].strip()}. [{chunk_id}]" for chunk_id, text in passages[:2]]
        return " ".join(sentences) or NOT_IN_PAPERS
    return "ok"


@app.post("/openai/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    model, messages = body["model"], body["messages"]
    state = STATE.setdefault(model, ModelState())

    purpose = purpose_of(messages)
    prompt_tokens = estimate_tokens(json.dumps(messages))
    # a rewrite is a short reply from the small model, like a check
    out_tokens = RNG.choice(CALIBRATION["output_tokens"]["check" if purpose == "contextualize" else purpose])
    # Groq's 429 said "Requested 1144" for a 1,024-token prompt that produced 120 tokens with
    # max_tokens=300: it charges about prompt + actual output, not prompt + max_tokens.
    # The stand-in knows its output length in advance, so it charges exactly that.
    requested = prompt_tokens + out_tokens

    broken = state.check(requested)
    if broken:
        name, usage, retry_after = broken
        message = (f"Rate limit reached for model `{model}` on {name}: Limit {usage.limit}, "
                   f"Used {round(usage.used)}, Requested {requested}. Please try again in {retry_after:.1f}s.")
        return JSONResponse(
            {"error": {"message": message, "type": "tokens", "code": "rate_limit_exceeded"}},
            status_code=429,
            headers={**rate_headers(state), "retry-after": str(math.ceil(retry_after))})   # Groq rounds up

    state.charge(requested)

    if RNG.random() < KNOBS["error_rate"]:
        return JSONResponse({"error": {"message": "stand-in simulated server error"}}, status_code=500)

    text = fake_answer(purpose, messages)
    reasoning_tokens = round(out_tokens * CALIBRATION["reasoning_share"])
    calib = CALIBRATION["models"].get(model, CALIBRATION["models"]["default"])

    IN_FLIGHT["count"] += 1
    slowdown = 1 + KNOBS["slowdown_per_inflight"] * (IN_FLIGHT["count"] - 1)
    if RNG.random() < KNOBS["slow_rate"]:
        slowdown *= KNOBS["slow_factor"]
    hang = RNG.random() < KNOBS["hang_rate"]
    first_token_s = RNG.choice(calib["first_token_ms"]) / 1000 * slowdown
    tokens_per_s = RNG.choice(calib["tokens_per_s"]) / slowdown

    async def stream():
        try:
            if hang:
                await asyncio.sleep(KNOBS["hang_s"])
                return
            await asyncio.sleep(first_token_s)
            pieces = re.findall(r"\S+\s*", text) or [text]
            per_piece_s = (out_tokens - reasoning_tokens) / max(len(pieces), 1) / tokens_per_s
            for piece in pieces:
                chunk = {"choices": [{"delta": {"content": piece}}]}
                yield f"data: {json.dumps(chunk)}\n\n"
                await asyncio.sleep(per_piece_s)
            usage = {"prompt_tokens": prompt_tokens, "completion_tokens": out_tokens,
                     "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}}
            yield f"data: {json.dumps({'choices': [], 'x_groq': {'usage': usage}})}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            IN_FLIGHT["count"] -= 1

    return StreamingResponse(stream(), media_type="text/event-stream", headers=rate_headers(state))


@app.post("/admin/knobs")
async def set_knobs(request: Request):
    KNOBS.update(await request.json())
    return KNOBS


@app.get("/admin/knobs")
async def get_knobs():
    return KNOBS


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--knobs", default="{}", help="JSON overrides, e.g. '{\"tpm\": 4000}'")
    args = parser.parse_args()
    KNOBS.update(json.loads(args.knobs))
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
