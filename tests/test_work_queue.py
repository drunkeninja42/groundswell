"""The Redis Stream work queue: bounded, at-least-once, one reply per request."""
import asyncio

from groundswell.work_queue import JobQueue


def job(n: int) -> dict:
    return {"request_id": f"r{n}", "question": f"question {n}", "user_id": "u1"}


async def make_queue(redis, **kwargs) -> JobQueue:
    queue = JobQueue(redis, **kwargs)
    await queue.setup()
    await queue.setup()   # a second worker starting up must not fail
    return queue


async def test_a_submitted_job_reaches_a_worker(redis):
    queue = await make_queue(redis)
    assert await queue.submit(job(1))
    entry_id, got = await queue.next_job("w1", block_ms=10)
    assert got == job(1)
    assert entry_id


async def test_an_empty_queue_returns_nothing(redis):
    queue = await make_queue(redis)
    assert await queue.next_job("w1", block_ms=10) is None


async def test_a_full_queue_refuses_new_jobs(redis):
    queue = await make_queue(redis, limit=2)
    assert await queue.submit(job(1))
    assert await queue.submit(job(2))
    assert not await queue.submit(job(3))


async def test_a_finished_job_leaves_the_queue(redis):
    queue = await make_queue(redis, limit=1)
    await queue.submit(job(1))
    entry_id, _ = await queue.next_job("w1", block_ms=10)
    assert not await queue.submit(job(2))   # still counted while it runs
    await queue.finish(entry_id, "r1", {"status": "ok"})
    assert await queue.submit(job(2))


async def test_a_job_held_by_a_dead_worker_goes_to_another(redis):
    queue = await make_queue(redis, claim_idle_ms=50)
    await queue.submit(job(1))
    entry_id, _ = await queue.next_job("dies", block_ms=10)   # never acknowledged
    assert await queue.next_job("w2", block_ms=10) is None    # not before the idle time
    await asyncio.sleep(0.1)
    claimed = await queue.next_job("w2", block_ms=10)
    assert claimed == (entry_id, job(1))


async def test_finishing_twice_delivers_one_reply(redis):
    queue = await make_queue(redis)
    await queue.submit(job(1))
    entry_id, _ = await queue.next_job("w1", block_ms=10)
    assert await queue.finish(entry_id, "r1", {"status": "ok", "reply": "first"})
    assert not await queue.finish(entry_id, "r1", {"status": "ok", "reply": "second"})
    assert await queue.wait_result("r1", timeout_s=0.5) == {"status": "ok", "reply": "first"}
    assert await queue.wait_result("r1", timeout_s=0.1) is None


async def test_no_reply_yet_times_out(redis):
    queue = await make_queue(redis)
    assert await queue.wait_result("nobody", timeout_s=0.1) is None


async def test_a_job_that_keeps_killing_workers_is_given_up(redis):
    queue = await make_queue(redis, claim_idle_ms=1, max_deliveries=2)
    await queue.submit(job(1))
    for worker in ("w1", "w2"):   # delivered twice, never finished
        assert await queue.next_job(worker, block_ms=10)
        await asyncio.sleep(0.02)
    assert await queue.next_job("w3", block_ms=10) is None
    reply = await queue.wait_result("r1", timeout_s=0.5)
    assert reply["status"] == "error" and reply["request_id"] == "r1"
    assert await queue.depth() == 0
