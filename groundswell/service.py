"""The Relay: admission control in front of the pipeline, and the record of each request.

Admission (design §7.3), decided the moment a request arrives:
  model service down         -> passages-only reply (breaker open, logged error)
  daily budget gone          -> passages-only reply (logged rate_limited)
  fits the deadline at full  -> reserve tokens on both models, wait our turn, run full
  fits only at lean          -> same, with setting C and no redraft ("weaker answer")
  fits nowhere               -> decline at once: "busy, try again in N s"
"""
import asyncio
import math
import time

from groundswell import config
from groundswell.breaker import CircuitBreaker
from groundswell.checks import citation_label, understand
from groundswell.limiter import ModelLimiter
from groundswell.llm import CallResult, chat
from groundswell.graph import build_chat_graph, run_graph
from groundswell.pipeline import run_pipeline
from groundswell.record import Recorder
from groundswell.retrieve import search_papers
from groundswell.utils import Deadline, wall_time

MODELS = (config.DRAFT_MODEL, config.CHECK_MODEL)
RUNNERS = {"plain": run_pipeline, "graph": run_graph}
BUSY = "We're at capacity right now. Please try again in about {seconds} seconds."
# The daily budget refills continuously, so "try again" is honest, but only
# a little frees up at a time: one more question may fit in N minutes, not everyone's.
DAILY_GONE = ("Our daily model budget is used up. It refills gradually through the day, so you can "
              "try again {when}. "
              "We can't write a checked answer right now, so here are the passages from the papers "
              "most related to your question, quoted exactly with their locations:\n\n{passages}")
PROVIDER_DOWN = ("The answering model isn't responding right now, so we can't write a checked answer. "
                 "Here are the passages from the papers most related to your question, quoted exactly "
                 "with their locations. Try again in about {seconds} seconds.\n\n{passages}")


class Relay:
    def __init__(self, retriever, client, scenario: str, source: str, run_name: str | None = None,
                 setting: str = config.DEFAULT_SETTING, retry_timeouts: bool = True,
                 search_delay_s: float = 0.0, force_full: bool = False, deadline_scale: float = 1.0,
                 engine: str = "plain", limiters: dict | None = None, breaker: CircuitBreaker | None = None,
                 index_version: int = config.INDEX_VERSION):
        if engine not in RUNNERS:
            raise ValueError(f"unknown engine: {engine}")
        self.engine = engine
        self.index_version = index_version   # which index this Relay's retriever searches (for traces)
        self.chat_graph = build_chat_graph() if engine == "graph" else None
        self.retriever = retriever
        self.client = client
        self.scenario = scenario
        self.source = source
        self.setting = setting
        self.retry_timeouts = retry_timeouts
        self.search_delay_s = search_delay_s
        self.force_full = force_full          # eval: always the chosen setting, never lean or declined
        self.deadline_scale = deadline_scale  # eval: longer deadlines so every question gets graded
        # In-process buckets by default; RedisModelLimiters when several workers share one budget.
        self.limiters = limiters or {model: ModelLimiter(model) for model in MODELS}
        self.breaker = breaker or CircuitBreaker()
        self.run_name = run_name or scenario
        self.recorder = Recorder(self.run_name)
        self.count = 0
        self.in_system = 0   # requests currently queued or running

    # ---- one request, start to finish ---------------------------------------
    async def handle(self, question: str, question_id: str = "", true_type: str | None = None,
                     patience_s: float | None = None, thread_id: str | None = None,
                     request_id: str | None = None, user_id: str = "", queued_s: float = 0.0) -> dict:
        """`thread_id` makes the request a turn in a conversation (graph engine only).
        From the work queue: the API worker's `request_id`, and `queued_s` already spent waiting,
        which counts against the person's deadline."""
        if thread_id and self.engine != "graph":
            raise ValueError("the plain pipeline keeps no conversation history; use engine='graph'")
        self.count += 1
        request_id = request_id or f"{self.run_name}-{self.count:04d}"   # run name keeps ids unique across runs
        question_type = understand(question)
        deadline = Deadline(config.DEADLINE_S[question_type] * self.deadline_scale, spent_s=queued_s)
        trace = {
            "question_id": question_id, "type": question_type, "true_type": true_type,
            "deadline_s": deadline.seconds, "patience_s": patience_s, "engine": self.engine, "thread_id": thread_id,
            "user_id": user_id, "queued_ms": round(queued_s * 1000), "index_version": self.index_version,
            "calls": [], "reserved": {m: 0 for m in MODELS}, "reserved_requests": {m: 0 for m in MODELS},
        }
        start_time = wall_time()
        self.in_system += 1
        trace["in_system_at_arrival"] = self.in_system

        status, reply, setting_label = "error", "", "none"   # a crash is an error, not a give-up
        try:
            status, reply, setting_label = await self.admit_and_run(question, deadline, trace, thread_id)
            trace["reply_ms"] = deadline.elapsed_ms()
        except asyncio.CancelledError:
            status = "timeout"
            trace["outcome"] = "gave_up"   # the (simulated) person stopped waiting
            raise
        finally:
            self.in_system -= 1
            row = await self.finish(request_id, start_time, deadline, status, reply, setting_label, trace)
        return row

    async def admit_and_run(self, question, deadline, trace, thread_id=None):
        level, wait = await self.admit(deadline, trace)
        if level == "provider_down":
            trace["outcome"] = "provider_down"
            return "error", await self.passages_reply(question, provider_down=True), "passages"
        if level == "passages":
            return "rate_limited", await self.passages_reply(question), "passages"
        if level == "declined":
            trace["outcome"] = "declined"
            return "rate_limited", BUSY.format(seconds=math.ceil(wait)), "none"

        queue_started = time.perf_counter()
        try:
            await asyncio.sleep(wait)   # our turn in the token bucket
        finally:   # record the wait actually spent, even if the person gave up during it
            trace["queue_wait_ms"] = round((time.perf_counter() - queue_started) * 1000)
        setting = self.setting if level == "full" else config.LEAN_SETTING
        label = setting if level == "full" else f"{setting}+lean"
        conversation = {"thread_id": thread_id} if thread_id else {}
        status, reply = await RUNNERS[self.engine](self, question, setting, level, deadline, trace,
                                                   **conversation)
        if status == "rate_limited" and not await self.day_left():
            # This request is the one that discovered the daily limit: give it passages too.
            return "rate_limited", await self.passages_reply(question), "passages"
        return status, reply, label

    # ---- admission -----------------------------------------------------------
    async def day_left(self) -> bool:
        full = config.RESERVE_TOKENS["full"]
        return all([await self.limiters[m].day_left(full[m]) for m in MODELS])

    async def admit(self, deadline, trace):
        if self.breaker.state == "open":
            trace["level"] = "provider_down"
            return "provider_down", 0.0
        if not await self.day_left():
            trace["level"] = "passages"
            return "passages", 0.0
        if self.force_full:
            trace["level"] = "full"
            return "full", await self.reserve(config.RESERVE_TOKENS["full"], trace)

        trace["admission"] = {}
        for level in ("full", "lean"):
            need = config.RESERVE_TOKENS[level]
            # New arrivals see less room (headroom) so in-flight redrafts and retries go first.
            wait = max([await self.limiters[m].wait_for(need[m], config.ARRIVAL_HEADROOM_TOKENS) for m in MODELS])
            trace["admission"][level] = round(wait, 2)
            if wait + config.SERVICE_P90_S[level] <= deadline.left():
                trace["level"] = level
                return level, await self.reserve(need, trace)
        trace["level"] = "declined"
        return "declined", wait

    async def reserve(self, need: dict, trace: dict) -> float:
        """Take tokens from both models' buckets now; returns how long we must wait."""
        waits = []
        for model in MODELS:
            waits.append(await self.limiters[model].take(need[model]))
            trace["reserved"][model] += need[model]
            trace["reserved_requests"][model] += 1
        return max(waits)

    async def reserve_redraft(self, trace) -> float:
        return await self.reserve(config.REDRAFT_TOKENS, trace)   # no headroom: in-flight work goes first

    # ---- model calls -----------------------------------------------------------
    async def call(self, model, purpose, messages, deadline, trace, max_tokens, reasoning_effort):
        result = CallResult(model=model, purpose=purpose)
        if not self.breaker.allow():   # the service is down: fail now instead of waiting out timeouts
            result.status = "error"
            result.attempts.append({"attempt": 1, "status": "error", "error": "breaker_open", "ms": 0})
            self.log_call(trace, result)
            return result
        try:
            await chat(self.client, self.limiters[model], model, purpose, messages, max_tokens,
                       deadline, reasoning_effort, retry_timeouts=self.retry_timeouts, result=result)
        finally:   # also when the person gives up mid-call: the tokens were still spent
            if result.status in ("ok", "error", "timeout"):   # a 429 is our pacing, not the service failing
                self.breaker.record(ok=result.status == "ok")
            if result.status == "cancelled":
                await self.limiters[model].record_usage(result.tokens_in + result.tokens_out)
            if not result.ms:   # cancelled mid-call: chat() never finished, so add up the attempts
                result.ms = sum(a.get("ms", 0) for a in result.attempts)
            self.log_call(trace, result)
        return result

    @staticmethod
    def log_call(trace, result: CallResult):
        purpose = result.purpose
        trace["calls"].append({
            "model": result.model, "purpose": purpose, "status": result.status, "ms": round(result.ms),
            "first_reasoning_ms": result.first_reasoning_ms, "first_token_ms": result.first_token_ms,
            "tokens_in": result.tokens_in, "tokens_out": result.tokens_out,
            "reasoning_tokens": result.reasoning_tokens, "retry_after": result.retry_after,
            "attempts": result.attempts,
            "ratelimit": {k: v for k, v in result.headers.items() if k.startswith("x-ratelimit")},
            "text": result.text if purpose == "check" else None,   # drafts are kept in trace["checks"]
        })

    async def passages_reply(self, question: str, provider_down: bool = False) -> str:
        """Daily budget gone or model service down: retrieval needs no model, so give
        verbatim cited passages."""
        minutes = [m for m in [await lim.minutes_until_day_frees() for lim in self.limiters.values()] if m]
        wait = max(minutes) if minutes else None
        when = f"in about {wait} minute{'s' if wait != 1 else ''}" if wait else "later today"
        try:
            hits, _, _, _ = await search_papers(self.retriever, question, self.setting)
        except TimeoutError:
            hits = []
        passages = "\n\n".join(
            f"({citation_label(h)}) \"{h['text'][:400]}\""
            for h in hits) or "(search is also unavailable right now)"
        if provider_down:
            return PROVIDER_DOWN.format(seconds=self.breaker.retry_in_s(), passages=passages)
        return DAILY_GONE.format(when=when, passages=passages)

    # ---- bookkeeping -----------------------------------------------------------
    async def finish(self, request_id, start_time, deadline, status, reply, setting_label, trace) -> dict:
        calls = trace["calls"]
        await self.settle_reservations(trace)

        total_ms = deadline.elapsed_ms()
        retry_ms = sum(c["ms"] - c["attempts"][-1].get("ms", 0) for c in calls)
        queue_ms = trace.get("queue_wait_ms", 0)
        trace["time_split_ms"] = {"waiting": queue_ms, "retrying": round(retry_ms),
                                  "working": round(total_ms - queue_ms - retry_ms)}
        trace["reply"] = reply

        row = {
            "request_id": request_id, "scenario": self.scenario, "source": self.source,
            "start_time": start_time,
            "first_token_ms": round(trace["reply_ms"]) if "reply_ms" in trace else "",
            "total_ms": round(total_ms), "status": status,
            "retries": sum(len(c["attempts"]) - 1 for c in calls) + trace.get("tool_retries", 0),
            "tokens_in": sum(c["tokens_in"] for c in calls),
            "tokens_out": sum(c["tokens_out"] for c in calls),
            "retrieval_setting": setting_label, "answer_grade": "",
        }
        self.recorder.write(row, trace)
        # The CSV row, plus what a caller over the network needs: the reply and how it ended.
        return {**row, "reply": reply, "outcome": trace.get("outcome"), "level": trace.get("level"),
                "queued_ms": trace.get("queued_ms")}

    async def settle_reservations(self, trace):
        """Give back what we reserved but didn't use (or take the extra we overspent)."""
        for model in MODELS:
            calls = [c for c in trace["calls"] if c["model"] == model]
            used_tokens = sum(c["tokens_in"] + c["tokens_out"] for c in calls)
            used_requests = sum(len(c["attempts"]) for c in calls)
            await self.limiters[model].settle(trace["reserved"][model] - used_tokens,
                                              trace["reserved_requests"][model] - used_requests)
