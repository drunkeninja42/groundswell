"""API worker -> Redis Stream -> answer workers, all in one process on fakeredis.

Most tests use a FakeRelay so they test the plumbing (queue, cache, fairness, kills,
index flips), not the answering; one test runs the real Relay on the stand-in.
"""
import asyncio
import time

import httpx
import pytest

from groundswell import config
from groundswell.answer_worker import AnswerWorker
from groundswell.api import create_api, user_key
from groundswell.cache import AnswerCache, IndexVersion
from groundswell.checks import understand
from groundswell.retrieve import Retriever
from groundswell.service import MODELS, Relay
from groundswell.shared_limiter import RedisModelLimiter
from groundswell.utils import Deadline, read_jsonl
from groundswell.work_queue import JobQueue
from standin import server

QUESTION = "What is the ratio loss in dynamic chunking?"


class FakeRelay:
    """Answers instantly (or after delay_s, or never) and says which index version it used."""

    def __init__(self, version: int, delay_s: float = 0.0, hang: bool = False):
        self.version, self.delay_s, self.hang = version, delay_s, hang
        self.setting = config.DEFAULT_SETTING
        self.questions = []

    async def handle(self, question, request_id=None, user_id="", queued_s=0.0, **_):
        self.questions.append(question)
        if question == "boom":
            raise ValueError("a bug in answering")
        if self.hang:
            await asyncio.Event().wait()
        await asyncio.sleep(self.delay_s)
        return {"request_id": request_id, "status": "ok", "outcome": "answered",
                "reply": f"v{self.version}: {question}", "queued_ms": round(queued_s * 1000)}


async def until(condition, timeout_s: float = 5.0):
    """Wait for a condition instead of guessing a sleep: the first request in a test
    also pays one-time costs (the first Lua script starts the Lua runtime)."""
    async with asyncio.timeout(timeout_s):
        while not await condition():
            await asyncio.sleep(0.01)


class Service:
    # Longer than any job here: a shorter claim time lets other loops take over jobs
    # that are still running and run them twice (seen while writing these tests).
    CLAIM_IDLE_MS = 3_000

    def __init__(self, redis, queue_limit=config.QUEUE_LIMIT):
        self.redis = redis
        self.queue = JobQueue(redis, limit=queue_limit, claim_idle_ms=self.CLAIM_IDLE_MS)
        self.cache, self.versions = AnswerCache(redis), IndexVersion(redis)
        self.api = httpx.AsyncClient(transport=httpx.ASGITransport(
            app=create_api(redis, self.queue, self.cache, self.versions)), base_url="http://api")
        self.workers = []

    def start_worker(self, relays: dict, name: str = "w1", concurrency: int = 4):
        async def relay_for_version(version):
            return relays[version]

        stop = asyncio.Event()
        worker = AnswerWorker(self.queue, relay_for_version, self.cache, self.versions, name,
                              concurrency=concurrency, block_ms=20)
        task = asyncio.create_task(worker.run(stop))
        self.workers.append((stop, task))
        return task

    async def ask(self, question: str, user: str = "u1") -> httpx.Response:
        return await self.api.post("/ask", json={"question": question, "user_id": user})

    async def close(self):
        for stop, task in self.workers:
            stop.set()
            task.cancel()
        await asyncio.gather(*(task for _, task in self.workers), return_exceptions=True)


@pytest.fixture
async def service(redis):
    built = Service(redis)
    await built.queue.setup()
    yield built
    await built.close()


async def test_a_question_goes_through_the_queue_to_a_worker(service):
    relay = FakeRelay(1)
    service.start_worker({1: relay})
    response = await service.ask("What is BM25?")
    assert response.status_code == 200
    assert response.json()["reply"] == "v1: What is BM25?"
    assert await service.queue.depth() == 0


async def test_a_repeated_question_is_answered_from_the_cache(service):
    relay = FakeRelay(1)
    service.start_worker({1: relay})
    await service.ask("What is BM25?")
    again = await service.ask("  what is BM25 ")
    assert again.json()["cache"] is True
    assert relay.questions == ["What is BM25?"]   # the second one never reached a worker


async def test_one_user_cannot_fill_the_queue(service):
    service.start_worker({1: FakeRelay(1, delay_s=0.3)})
    heavy = await asyncio.gather(*(service.ask(f"q{i}", user="heavy")
                                   for i in range(config.USER_MAX_IN_FLIGHT + 1)))
    statuses = sorted(r.status_code for r in heavy)
    assert statuses == [200] * config.USER_MAX_IN_FLIGHT + [429]
    refused = next(r for r in heavy if r.status_code == 429).json()
    assert refused["error"] == "too_many_in_flight" and refused["retry_after_s"] > 0


async def test_other_users_are_served_while_one_is_at_its_cap(service):
    service.start_worker({1: FakeRelay(1, delay_s=0.3)})
    heavy = [asyncio.create_task(service.ask(f"q{i}", user="heavy")) for i in range(config.USER_MAX_IN_FLIGHT)]

    async def heavy_at_cap():
        return await service.redis.zcard(user_key("heavy")) == config.USER_MAX_IN_FLIGHT
    await until(heavy_at_cap)
    light = await service.ask("light question", user="light")
    assert light.status_code == 200
    await asyncio.gather(*heavy)


async def test_a_full_queue_says_when_to_try_again(redis):
    service = Service(redis, queue_limit=1)
    await service.queue.setup()
    await service.queue.submit({"request_id": "waiting", "question": "q", "user_id": "other", "arrived": 0})
    response = await service.ask("What is BM25?")
    assert response.status_code == 503
    assert response.json() == {"error": "queue_full", "retry_after_s": config.QUEUE_RETRY_S}
    assert response.headers["retry-after"] == str(config.QUEUE_RETRY_S)
    assert await redis.zcard(user_key("u1")) == 0   # a refused request holds no slot


async def test_a_job_left_by_a_dead_worker_is_finished_by_another(service):
    service.queue.claim_idle_ms = 100   # quick rescue; the rescuer's job is instant
    stuck = FakeRelay(1, hang=True)
    dying = service.start_worker({1: stuck}, name="dies", concurrency=1)
    asking = asyncio.create_task(service.ask("What is BM25?"))

    async def taken():
        return bool(stuck.questions)
    await until(taken)                # "dies" has taken the job and is stuck on it
    dying.cancel()                    # the process is killed: no ack, no reply
    rescuer = FakeRelay(1)
    service.start_worker({1: rescuer}, name="rescuer")
    response = await asyncio.wait_for(asking, timeout=5)
    assert response.status_code == 200
    assert rescuer.questions == ["What is BM25?"]
    assert await service.queue.depth() == 0


async def test_a_crashing_job_does_not_stop_the_worker(service):
    relay = FakeRelay(1)
    service.start_worker({1: relay}, concurrency=1)
    await service.queue.submit({"request_id": "bad", "question": "boom", "user_id": "u9", "arrived": time.time()})
    response = await service.ask("What is BM25?")
    assert response.status_code == 200


async def test_an_index_flip_moves_new_jobs_but_not_running_ones(service):
    old, new = FakeRelay(1, delay_s=0.4), FakeRelay(2)
    service.start_worker({1: old, 2: new})
    running = asyncio.create_task(service.ask("asked before the flip"))

    async def started():
        return bool(old.questions)
    await until(started)
    await service.versions.flip(2, [["http://shard-v2"]])
    after = await service.ask("asked after the flip")
    before = await running
    assert before.json()["reply"] == "v1: asked before the flip"
    assert after.json()["reply"] == "v2: asked after the flip"
    setting = config.DEFAULT_SETTING
    assert await service.cache.get("asked before the flip", setting, 1) is not None
    assert await service.cache.get("asked before the flip", setting, 2) is None


async def test_a_lost_request_does_not_lock_its_user_out(service, redis):
    service.start_worker({1: FakeRelay(1)})
    stale = time.time() - config.USER_SLOT_TTL_S - 1   # left behind by a dead API worker
    await redis.zadd(user_key("u1"), {f"lost{i}": stale for i in range(config.USER_MAX_IN_FLIGHT)})
    assert (await service.ask("What is BM25?")).status_code == 200


async def test_a_running_job_is_not_taken_over_by_another_loop(service):
    slow = FakeRelay(1, delay_s=0.5)
    service.queue.claim_idle_ms = 2_000
    service.start_worker({1: slow}, concurrency=4)
    await service.ask("What is BM25?")
    assert slow.questions == ["What is BM25?"]   # ran once, though three loops sat idle


def test_a_live_job_outlasts_no_claim_time():
    # The rule the test above depends on, for the real settings: a job is given up on
    # by its deadline, so a claim time beyond the longest deadline never steals a live job.
    longest_job_s = max(config.DEADLINE_S.values()) + config.REPLY_GRACE_S
    assert config.CLAIM_IDLE_MS / 1000 > longest_job_s


def test_time_already_spent_counts_against_the_deadline():
    assert Deadline(10, spent_s=3).left() == pytest.approx(7, abs=0.05)


@pytest.fixture
async def real_relay(redis, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "BASE_URL", "http://standin/openai/v1")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    server.STATE.clear()
    server.KNOBS.update(tpm=8_000, rpm=30, tpd=200_000, rpd=1_000, error_rate=0.0, hang_rate=0.0,
                        slow_rate=0.0, check_fail_rate=0.0, not_in_papers_rate=0.0)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app))
    limiters = {model: RedisModelLimiter(redis, model) for model in MODELS}
    return Relay(Retriever(), client, scenario="test", source="stand-in", engine="graph", limiters=limiters)


async def test_the_real_relay_answers_through_the_service(service, real_relay):
    service.start_worker({config.INDEX_VERSION: real_relay})
    response = await service.ask(QUESTION)
    body = response.json()
    assert response.status_code == 200 and body["status"] == "ok"
    assert "Dynamic Chunking" in body["reply"]
    trace = read_jsonl(real_relay.recorder.traces_path)[-1]
    assert trace["user_id"] == "u1" and trace["request_id"] == body["request_id"]


async def test_queue_time_is_recorded_and_spent(real_relay):
    row = await real_relay.handle(QUESTION, request_id="given-id", queued_s=3.0)
    trace = read_jsonl(real_relay.recorder.traces_path)[-1]
    assert row["request_id"] == "given-id"
    assert trace["queued_ms"] == 3000
    assert int(row["total_ms"]) >= 3000


async def test_a_job_that_waited_out_its_deadline_is_not_worked_on(real_relay):
    row = await real_relay.handle(QUESTION, queued_s=config.DEADLINE_S[understand(QUESTION)] - 0.5)
    trace = read_jsonl(real_relay.recorder.traces_path)[-1]
    assert row["status"] == "rate_limited" and trace["outcome"] == "declined"
    assert trace["calls"] == []
