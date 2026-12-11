import asyncio
import time

import httpx
import numpy as np
import pytest

from groundswell.embed_service import MicroBatcher, create_app


class FakeModel:
    """Embeds a text as [len(text), batch size], and remembers every batch it was given."""

    def __init__(self, fail: bool = False):
        self.batches = []
        self.fail = fail

    def __call__(self, texts: list[str]) -> np.ndarray:
        self.batches.append(list(texts))
        if self.fail:
            raise RuntimeError("model crashed")
        return np.array([[len(t), len(texts)] for t in texts], dtype=np.float32)


def run(coroutine):
    return asyncio.run(coroutine)


async def embed_all(batcher, texts):
    return await asyncio.gather(*(batcher.embed(t) for t in texts), return_exceptions=True)


def test_concurrent_calls_share_one_batch():
    model = FakeModel()
    texts = ["a", "bb", "ccc", "dddd"]
    vectors = run(embed_all(MicroBatcher(model, max_batch=8, max_wait_ms=50), texts))
    assert model.batches == [texts]
    assert [v.tolist() for v in vectors] == [[1, 4], [2, 4], [3, 4], [4, 4]]   # each caller gets its own row


def test_a_full_batch_goes_without_waiting():
    model = FakeModel()
    batcher = MicroBatcher(model, max_batch=4, max_wait_ms=300)
    started = time.perf_counter()
    run(embed_all(batcher, ["t"] * 10))
    assert [len(b) for b in model.batches] == [4, 4, 2]
    assert time.perf_counter() - started < 0.6   # only the last, partial batch waits (300 ms), not all three


def test_batch_size_one_never_waits():
    batcher = MicroBatcher(FakeModel(), max_batch=1, max_wait_ms=10_000)
    started = time.perf_counter()
    run(embed_all(batcher, ["a", "b"]))
    assert time.perf_counter() - started < 1


def test_a_lone_call_waits_about_max_wait():
    batcher = MicroBatcher(FakeModel(), max_batch=8, max_wait_ms=100)
    started = time.perf_counter()
    run(batcher.embed("alone"))
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert 90 <= elapsed_ms < 400


def test_a_failing_batch_raises_in_every_caller():
    batcher = MicroBatcher(FakeModel(fail=True), max_batch=8, max_wait_ms=20)
    results = run(embed_all(batcher, ["a", "b", "c"]))
    assert all(isinstance(r, RuntimeError) for r in results)


def test_the_batcher_keeps_serving_after_a_failure():
    model = FakeModel(fail=True)
    batcher = MicroBatcher(model, max_batch=8, max_wait_ms=20)

    async def scenario():
        with pytest.raises(RuntimeError):
            await batcher.embed("first")
        model.fail = False
        return await batcher.embed("second")

    assert run(scenario()).tolist() == [6, 1]


def test_a_caller_that_gave_up_does_not_break_the_batch():
    model = FakeModel()
    batcher = MicroBatcher(model, max_batch=8, max_wait_ms=50)

    async def scenario():
        impatient = asyncio.create_task(batcher.embed("gives up"))
        patient = asyncio.create_task(batcher.embed("waits"))
        await asyncio.sleep(0.01)
        impatient.cancel()
        return await patient

    assert run(scenario()).tolist() == [5, 1]
    assert model.batches == [["waits"]]   # no model work for a caller who is no longer waiting


def test_embed_endpoint():
    async def scenario():
        app = create_app(MicroBatcher(FakeModel(), max_batch=8, max_wait_ms=20))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://embed") as client:
            replies = await asyncio.gather(*(client.post("/embed", json={"text": t}) for t in ["ab", "abc"]))
        return [r.json()["vector"] for r in replies]

    assert run(scenario()) == [[2, 2], [3, 2]]
