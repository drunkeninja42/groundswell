"""A scripted model for testing the request pipeline: every model call returns the
next reply from a list, instantly. Both engines (plain and graph) run on the same
script, so any difference in what they do comes from their control flow alone.
"""
import asyncio
import json
from dataclasses import dataclass, field, replace

from groundswell.llm import CallResult
from groundswell.service import Relay
from groundswell.utils import Deadline

QUESTION = "How many layers are in the encoder?"
GOOD = "The encoder has six identical layers [AIAYN-c1]."
UNKNOWN_CITATION = "The encoder has six identical layers [AIAYN-c9]."


def hit(cosine: float) -> dict:
    return {"id": "AIAYN-c1", "paper": "AIAYN", "section": "3.1 Encoder", "page": 3,
            "text": "The encoder is composed of a stack of N = 6 identical layers.",
            "bm25_rank": 1, "cosine": cosine, "rerank": None}


RELEVANT, UNRELATED = [hit(0.8)], [hit(0.3)]


def reply(text: str) -> CallResult:
    return CallResult(model="", purpose="", text=text)


def verdict(name: str) -> CallResult:
    return reply(json.dumps({"verdict": name, "problem": f"scripted {name}"}))


def failed(status: str) -> CallResult:
    return CallResult(model="", purpose="", status=status)


@dataclass
class Scenario:
    replies: list
    status: str
    outcome: str
    purposes: list
    hits: list = field(default_factory=lambda: RELEVANT)
    level: str = "full"
    deadline_s: float = 30.0
    tool_timeout: bool = False
    call_delay_s: float = 0.0
    missing: list = field(default_factory=list)   # shards that did not answer the search


SCENARIOS = {
    "answered": Scenario([reply(GOOD), verdict("pass")], "ok", "answered", ["draft", "check"]),
    "low_score": Scenario([], "ok", "refused_low_score", [], hits=UNRELATED),
    "not_in_papers": Scenario([reply("NOT_IN_PAPERS")], "ok", "refused_not_in_papers", ["draft"]),
    "redraft_pass": Scenario([reply(GOOD), verdict("unsupported"), reply(GOOD), verdict("pass")],
                             "ok", "answered_after_redraft", ["draft", "check", "redraft", "check"]),
    "redraft_fail": Scenario([reply(GOOD), verdict("unsupported"), reply(GOOD), verdict("unsupported")],
                             "ok", "refused_failed_check", ["draft", "check", "redraft", "check"]),
    "off_topic": Scenario([reply(GOOD), verdict("off_topic")], "ok", "refused_failed_check",
                          ["draft", "check"]),
    "lean_no_redraft": Scenario([reply(GOOD), verdict("unsupported")], "ok", "refused_failed_check",
                                ["draft", "check"], level="lean"),
    "bad_citation": Scenario([reply(UNKNOWN_CITATION), reply(GOOD), verdict("pass")],
                             "ok", "answered_after_redraft", ["draft", "redraft", "check"]),
    "draft_error": Scenario([failed("error")], "error", "draft_error", ["draft"]),
    "check_unavailable": Scenario([reply(GOOD), failed("timeout")], "timeout", "check_unavailable",
                                  ["draft", "check"]),
    "tool_timeout": Scenario([], "error", "tool_timeout", [], tool_timeout=True),
    "deadline_stop": Scenario([], "timeout", "deadline_stop", [], deadline_s=0.1),
    # Round 1 fits (2.75 s > draft + check p90 of 2.7 s); after two 50 ms calls round 2 doesn't.
    "no_time_to_redraft": Scenario([reply(GOOD), verdict("unsupported")], "ok", "refused_failed_check",
                                   ["draft", "check"], deadline_s=2.75, call_delay_s=0.05),
    # Sharded search (stage 4a). Relevant hits from the shards that answered: answer from those.
    "partial_answered": Scenario([reply(GOOD), verdict("pass")], "ok", "answered", ["draft", "check"],
                                 missing=[1]),
    # Nothing relevant, but a shard is missing: it may hold the answer, so never say "not covered".
    "partial_low_score": Scenario([], "error", "shards_missing", [], hits=UNRELATED, missing=[1]),
    "no_shard_answered": Scenario([], "error", "shards_missing", [], hits=[], missing=[0, 1]),
}


class ScriptedRelay:
    """Has exactly what the pipeline uses from a Relay. It is also its own 'retriever',
    so the scripted search knows which hits to return."""

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.replies = list(scenario.replies)
        self.retriever = self
        self.search_delay_s = 0.0
        self.questions_searched = []
        self.prompts = []   # (purpose, messages) of every call

    async def call(self, model, purpose, messages, deadline, trace, max_tokens, reasoning_effort):
        await asyncio.sleep(self.scenario.call_delay_s)
        self.prompts.append((purpose, messages))
        result = replace(self.replies.pop(0), model=model, purpose=purpose)
        Relay.log_call(trace, result)
        return result

    async def reserve_redraft(self, trace) -> float:
        return 0.0


async def scripted_search(retriever, question, setting, delay_s=0.0):
    retriever.questions_searched.append(question)
    if retriever.scenario.tool_timeout:
        raise TimeoutError
    return retriever.scenario.hits, 1.0, 1, retriever.scenario.missing


def patch_search(monkeypatch, *modules):
    for module in modules:
        monkeypatch.setattr(module, "search_papers", scripted_search)


async def run_engine(engine, scenario: Scenario, relay=None, trace=None, **kwargs):
    """Run one request through an engine; returns (status, reply, trace)."""
    trace = {"calls": []} if trace is None else trace
    status, text = await engine(relay or ScriptedRelay(scenario), QUESTION, "A", scenario.level,
                                Deadline(scenario.deadline_s), trace, **kwargs)
    return status, text, trace
