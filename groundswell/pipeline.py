"""The six steps for one admitted request (design §5).

  1 understand -> done at admission (it sets the deadline)
  2 retrieve   -> search_papers tool
  3 decide     -> refuse early if nothing relevant was found
  4 draft      -> big model writes a cited answer (or NOT_IN_PAPERS)
  5 check      -> 5a citations in code, 5b claims by the small model; one redraft if fixable
  6 send       -> render citations; the person sees nothing before this point.
                  The checked answer is sent whole, so first_token_ms == total_ms (owned cost
                  of hold-until-checked; streaming a finished answer in pieces would be cosmetic).

Every function returns (status, reply). status is the CSV status: ok / rate_limited / timeout / error.
"""
import asyncio

from groundswell import config
from groundswell.checks import citation_check, clean_dashes, parse_verdict, render_citations
from groundswell.prompts import NOT_IN_PAPERS, check_messages, draft_messages
from groundswell.retrieve import Retriever, search_papers

REFUSAL = "The papers don't cover this, so I won't guess."
UNVERIFIED = "I couldn't produce an answer I could verify against the papers, so I won't guess."
TOO_SLOW = "Sorry, I couldn't finish a checked answer in time. Please try again in a minute."
FIXABLE = ("unsupported", "incomplete")   # off_topic means wrong passages: redrafting won't help


async def run_pipeline(relay, question: str, setting: str, level: str, deadline, trace: dict):
    # Step 2: retrieve (the tool)
    try:
        hits, tool_ms, tool_attempts, missing = await search_papers(
            relay.retriever, question, setting, delay_s=relay.search_delay_s)
    except TimeoutError:
        trace["outcome"] = "tool_timeout"
        return "error", TOO_SLOW
    top = Retriever.top_score(hits, setting)
    threshold = config.MIN_RERANK if config.SETTINGS[setting]["rerank"] else config.MIN_COSINE
    trace["retrieval"] = {
        "setting": setting, "tool_ms": round(tool_ms), "tool_attempts": tool_attempts,
        "top_score": top, "threshold": threshold, "missing_shards": missing,
        "hits": [{k: h[k] for k in ("id", "bm25_rank", "cosine", "rerank")} for h in hits],
    }
    trace["tool_retries"] = tool_attempts - 1

    # Step 3: decide — nothing relevant enough, refuse without spending tokens
    if top < threshold:
        if missing:   # a shard that did not answer may hold it: "not covered" could be false
            trace["outcome"] = "shards_missing"
            return "error", TOO_SLOW
        trace["outcome"] = "refused_low_score"
        return "ok", REFUSAL

    # Steps 4 + 5, with at most one redraft at the full level
    feedback = None
    rounds = 2 if level == "full" else 1
    for round_number in range(1, rounds + 1):
        needed_s = config.STEP_P90_S["draft"] + config.STEP_P90_S["check"]
        if round_number == 1 and deadline.left() < needed_s:
            trace["outcome"] = "deadline_stop"
            return "timeout", TOO_SLOW
        if round_number == 2:
            if deadline.left() < needed_s:
                break   # no time for a second try: refuse honestly below, not "too slow"
            wait = await relay.reserve_redraft(trace)
            if wait + needed_s > deadline.left():
                break   # no time for a second try: refuse honestly below
            await asyncio.sleep(wait)

        draft = await relay.call(config.DRAFT_MODEL, "redraft" if feedback else "draft",
                                 draft_messages(question, hits, feedback), deadline, trace,
                                 config.DRAFT_MAX_TOKENS, config.DRAFT_REASONING)
        if draft.status != "ok":
            trace["outcome"] = f"draft_{draft.status}"
            return draft.status, TOO_SLOW
        answer = clean_dashes(draft.text.strip())   # gpt-oss writes ids with typographic dashes
        if NOT_IN_PAPERS in answer:   # also catches "NOT_IN_PAPERS." or a short explanation
            trace["outcome"] = "refused_not_in_papers"   # refusing is the safe side: skip the check
            return "ok", REFUSAL

        verdict = await check_answer(relay, question, answer, hits, deadline, trace)
        trace.setdefault("checks", []).append({"round": round_number, "draft": answer, **verdict})
        if verdict["verdict"] == "pass":
            trace["outcome"] = "answered" if round_number == 1 else "answered_after_redraft"
            return "ok", render_citations(answer, hits)          # Step 6: send
        if verdict["verdict"] == "call_failed":
            trace["outcome"] = "check_unavailable"               # never ship an unchecked answer
            return verdict["status"], TOO_SLOW
        if verdict["verdict"] not in FIXABLE:
            break
        feedback = verdict["problem"]

    trace["outcome"] = "refused_failed_check"
    return "ok", UNVERIFIED


async def check_answer(relay, question, answer, hits, deadline, trace) -> dict:
    """5a in code first (free); only if it passes do we pay for 5b."""
    ok, problems = citation_check(answer, hits)
    if not ok:
        return {"verdict": "unsupported", "problem": "; ".join(problems), "by": "code"}
    claim = await relay.call(config.CHECK_MODEL, "check", check_messages(question, answer, hits),
                             deadline, trace, config.CHECK_MAX_TOKENS, config.CHECK_REASONING)
    if claim.status != "ok":
        return {"verdict": "call_failed", "status": claim.status, "problem": "", "by": "model"}
    return {**parse_verdict(claim.text), "by": "model"}
