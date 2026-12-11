import json

import httpx
import pytest

from groundswell.prompts import DRAFT_SYSTEM, contextualize_messages
from standin import server

URL = "http://standin/openai/v1/chat/completions"
DRAFT_BODY = {
    "model": "openai/gpt-oss-120b", "max_tokens": 100, "stream": True,
    "messages": [
        {"role": "system", "content": DRAFT_SYSTEM},
        {"role": "user", "content": "Passages:\n[AIAYN-c7] (AIAYN, 3.2.2, p.5)\nWe use 8 heads. More text.\n\nQuestion: heads?"},
    ],
}


@pytest.fixture
def client():
    server.STATE.clear()
    server.KNOBS.update(tpm=8_000, rpm=30, tpd=200_000, error_rate=0.0, not_in_papers_rate=0.0,
                        slow_rate=0.0, hang_rate=0.0)
    transport = httpx.ASGITransport(app=server.app)
    return httpx.AsyncClient(transport=transport)


async def test_streams_answer_with_usage_and_headers(client, monkeypatch):
    monkeypatch.setitem(server.CALIBRATION["models"]["default"], "first_token_ms", [1])
    resp = await client.post(URL, json=DRAFT_BODY)
    assert resp.status_code == 200
    assert "x-ratelimit-limit-tokens" in resp.headers
    assert "x-ratelimit-remaining-requests" in resp.headers
    lines = [line[6:] for line in resp.text.splitlines() if line.startswith("data: {")]
    chunks = [json.loads(line) for line in lines]
    text = "".join(c["choices"][0]["delta"]["content"] for c in chunks if c["choices"])
    assert "[AIAYN-c7]" in text
    assert chunks[-1]["x_groq"]["usage"]["completion_tokens"] > 0


async def test_over_token_limit_gets_429_with_retry_after(client):
    server.KNOBS["tpm"] = 50   # smaller than one request
    resp = await client.post(URL, json=DRAFT_BODY)
    assert resp.status_code == 429
    assert float(resp.headers["retry-after"]) > 0
    assert "tokens per minute" in resp.json()["error"]["message"]


def test_stand_in_drafts_cite_new_corpus_ids():
    messages = [{"role": "system", "content": DRAFT_SYSTEM},
                {"role": "user", "content": "Passages:\n[P2101_05056-c18] (P2101_05056, 2, p.3)\n"
                                            "We train on 8 GPUs. More text.\n\nQuestion: GPUs?"}]
    assert "[P2101_05056-c18]" in server.fake_answer("draft", messages)


def test_stand_in_rewrites_a_follow_up_as_the_question_itself():
    messages = contextualize_messages("And the decoder?", [{"question": "Encoder layers?", "reply": "Six."}])
    assert server.purpose_of(messages) == "contextualize"
    assert server.fake_answer("contextualize", messages) == "And the decoder?"


def test_stand_in_draws_are_not_shifted_by_other_code_using_random(monkeypatch):
    """LangGraph draws from the global `random` for its ids; the stand-in must not share it."""
    import random
    monkeypatch.setitem(server.KNOBS, "check_fail_rate", 0.5)

    def verdicts(interfere: bool) -> list[str]:
        server.RNG.seed(7)
        out = []
        for _ in range(20):
            if interfere:
                random.random()
            out.append(server.fake_answer("check", []))
        return out

    assert verdicts(interfere=False) == verdicts(interfere=True)
