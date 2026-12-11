import json

import httpx

from groundswell import config
from groundswell.evals.judge import judge, parse_judgement, refusal_judgement
from groundswell.limiter import ModelLimiter

HITS = [{"id": "AIAYN-c3", "paper": "AIAYN", "section": "3.1 Encoder", "page": 3,
         "text": "The encoder is composed of a stack of N = 6 identical layers."}]


def test_parse_reads_claims_and_correctness():
    text = '{"claims": [{"text": "6 layers", "supported": true}], "correctness": "correct"}'
    assert parse_judgement(text) == {
        "claims": [{"text": "6 layers", "supported": True}], "correctness": "correct"}


def test_parse_accepts_json_inside_a_code_fence():
    assert parse_judgement('```json\n{"claims": [], "correctness": "wrong"}\n```')["correctness"] == "wrong"


def test_parse_reports_broken_output():
    assert parse_judgement("I think it is fine") == {"error": "judge_error"}
    assert parse_judgement('{"claims": [], "correctness": "maybe"}') == {"error": "judge_error"}
    assert parse_judgement('{"claims": [{"text": "x", "supported": "yes"}], "correctness": "correct"}') == {"error": "judge_error"}
    assert parse_judgement('{"correctness": "correct"}') == {"error": "judge_error"}


def test_a_refusal_is_judged_without_a_model_call():
    assert refusal_judgement(unanswerable=True) == {"claims": [], "correctness": "correct"}
    assert refusal_judgement(unanswerable=False) == {"claims": [], "correctness": "wrong"}


def sse(text: str) -> bytes:
    chunks = [
        {"choices": [{"delta": {"content": text}}]},
        {"choices": [], "x_groq": {"usage": {"prompt_tokens": 400, "completion_tokens": 60}}},
    ]
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"


def client_answering(response):
    return httpx.AsyncClient(transport=httpx.MockTransport(lambda request: response))


async def test_judge_returns_the_judgement_and_its_token_cost():
    reply = '{"claims": [{"text": "6 layers", "supported": true}], "correctness": "correct"}'
    client = client_answering(httpx.Response(200, content=sse(reply)))
    result = await judge(client, ModelLimiter(config.JUDGE_MODEL), "How many layers?",
                         "Six layers [AIAYN-c3].", HITS, "6 identical layers")
    assert result["correctness"] == "correct"
    assert result["claims"] == [{"text": "6 layers", "supported": True}]
    assert result["tokens"] == 460


async def test_judge_call_that_fails_is_a_judge_error_not_a_grade():
    client = client_answering(httpx.Response(500, content=b"boom"))
    result = await judge(client, ModelLimiter(config.JUDGE_MODEL), "q", "a", HITS, "e")
    assert result["error"] == "judge_error"
    assert "correctness" not in result
