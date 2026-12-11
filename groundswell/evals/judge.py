"""The eval judge: one model call that grades one answer.

It returns two things at once, to halve the token cost:
  claims       every factual claim in the answer, and whether the retrieved passages support it
               (an unsupported claim is a hallucination)
  correctness  the answer compared with the expected answer

The judge is itself a model, so its grades are only trusted after they are
compared with grades given by hand (bench/judge_agreement.py).
"""
from groundswell import config
from groundswell.llm import chat
from groundswell.prompts import judge_messages
from groundswell.utils import Deadline, extract_json

CORRECTNESS = ("correct", "partial", "wrong")
JUDGE_ERROR = {"error": "judge_error"}


def valid_claim(claim) -> bool:
    return isinstance(claim, dict) and isinstance(claim.get("text"), str) and isinstance(claim.get("supported"), bool)


def parse_judgement(text: str) -> dict:
    """An unreadable reply is a judge_error. It is never counted as correct or wrong."""
    reply = extract_json(text)
    if reply is None:
        return dict(JUDGE_ERROR)
    claims = reply.get("claims")
    if not isinstance(claims, list) or not all(valid_claim(c) for c in claims):
        return dict(JUDGE_ERROR)
    if reply.get("correctness") not in CORRECTNESS:
        return dict(JUDGE_ERROR)
    return {"claims": [{"text": c["text"], "supported": c["supported"]} for c in claims],
            "correctness": reply["correctness"]}


def refusal_judgement(unanswerable: bool) -> dict:
    """A refusal makes no claims, and is right exactly when the papers hold no answer.
    No model call needed."""
    return {"claims": [], "correctness": "correct" if unanswerable else "wrong"}


async def judge(client, limiter, question: str, answer: str, passages: list[dict], expected: str) -> dict:
    result = await chat(client, limiter, config.JUDGE_MODEL, "judge",
                        judge_messages(question, answer, passages, expected),
                        config.JUDGE_MAX_TOKENS, Deadline(config.JUDGE_TIMEOUT_S))
    tokens = result.tokens_in + result.tokens_out
    if result.status != "ok":
        return {**JUDGE_ERROR, "status": result.status, "tokens": tokens}
    return {**parse_judgement(result.text), "tokens": tokens}
