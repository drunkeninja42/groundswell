import asyncio

import httpx
import pytest
from fastapi import FastAPI

from groundswell import config
from groundswell.graph import run_graph
from groundswell.pipeline import TOO_SLOW, run_pipeline
from groundswell.retrieve import Retriever
from groundswell.scatter import ShardedRetriever, load_chunk_store
from groundswell.shard_server import create_app
from groundswell.shards import ShardIndex, build_shards, load_stats, shard_of
from tests import scripted

QUESTION = "How many identical layers are in the encoder?"
SHARDS = 2


class Router(httpx.AsyncBaseTransport):
    """Sends each request to the in-process app named by its host, e.g. http://shard0."""

    def __init__(self, apps: dict):
        self.transports = {host: httpx.ASGITransport(app=app, raise_app_exceptions=False)
                           for host, app in apps.items()}
        self.calls = []

    async def handle_async_request(self, request):
        self.calls.append(request.url.host)
        return await self.transports[request.url.host].handle_async_request(request)


def broken_app():
    app = FastAPI()

    @app.post("/search")
    async def search():
        raise RuntimeError("shard crashed")
    return app


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


@pytest.fixture(scope="module")
def folder(retriever, tmp_path_factory):
    return build_shards(retriever.index_for(300), SHARDS, tmp_path_factory.mktemp("v1"))


@pytest.fixture(scope="module")
def shard_apps(folder):
    stats = load_stats(folder)
    return {f"shard{s}": create_app(ShardIndex(folder / f"shard{s}", stats)) for s in range(SHARDS)}


def sharded(retriever, folder, apps, deadline_s=5.0):
    router = Router(apps)
    client = httpx.AsyncClient(transport=router)
    replicas = [[f"http://shard{s}"] for s in range(SHARDS)]
    return ShardedRetriever(replicas, load_chunk_store(folder), retriever.embedder, retriever.reranker,
                            client, deadline_s), router


@pytest.mark.parametrize("setting", ["A", "D"])
def test_sharded_hits_equal_the_single_index_hits(retriever, folder, shard_apps, monkeypatch, setting):
    monkeypatch.setattr(config, "FUSION_CANDIDATES", len(retriever.index_for(300).chunks))
    remote, _ = sharded(retriever, folder, shard_apps)
    hits, missing = asyncio.run(remote.search(QUESTION, setting))
    assert missing == []
    assert hits == retriever.search(QUESTION, setting)


def test_a_crashed_shard_leaves_a_partial_answer(retriever, folder, shard_apps):
    apps = {**shard_apps, "shard1": broken_app()}
    remote, _ = sharded(retriever, folder, apps)
    hits, missing = asyncio.run(remote.search(QUESTION, "A", k=10))
    assert missing == [1]
    assert hits and all(shard_of(h["paper"], SHARDS) == 0 for h in hits)


def test_a_shard_past_the_deadline_is_left_out(retriever, folder, shard_apps):
    stats = load_stats(folder)
    slow = create_app(ShardIndex(folder / "shard1", stats), delay_ms=2_000)
    remote, _ = sharded(retriever, folder, {**shard_apps, "shard1": slow}, deadline_s=0.3)
    hits, missing = asyncio.run(remote.search(QUESTION, "A"))
    assert missing == [1] and hits


def test_a_paper_filter_asks_only_the_shard_that_owns_the_paper(retriever, folder, shard_apps):
    remote, router = sharded(retriever, folder, shard_apps)
    hits, missing = asyncio.run(remote.search(QUESTION, "A", paper="HNET"))
    assert router.calls == [f"shard{shard_of('HNET', SHARDS)}"]
    assert hits and {h["paper"] for h in hits} == {"HNET"}


# ---- replicas and hedging -----------------------------------------------------------------
def replicated(retriever, folder, apps, hedge_after_s, deadline_s=5.0):
    """Two replicas per shard: http://shard0a, http://shard0b, ..."""
    router = Router(apps)
    replicas = [[f"http://shard{s}a", f"http://shard{s}b"] for s in range(SHARDS)]
    remote = ShardedRetriever(replicas, load_chunk_store(folder), retriever.embedder, retriever.reranker,
                              httpx.AsyncClient(transport=router), deadline_s, hedge_after_s)
    return remote, router


@pytest.fixture(scope="module")
def replica_apps(folder):
    stats = load_stats(folder)
    healthy = {f"shard{s}{r}": create_app(ShardIndex(folder / f"shard{s}", stats))
               for s in range(SHARDS) for r in "ab"}
    slow_first = {**healthy, "shard0a": create_app(ShardIndex(folder / "shard0", stats), delay_ms=2_000)}
    return healthy, slow_first


def timed_search(remote, *args, **kwargs):
    async def run():
        started = asyncio.get_running_loop().time()
        result = await remote.search(*args, **kwargs)
        return result, asyncio.get_running_loop().time() - started
    return asyncio.run(run())


def test_a_slow_replica_is_hedged_and_the_fast_answer_wins(retriever, folder, replica_apps):
    _, slow_first = replica_apps
    remote, router = replicated(retriever, folder, slow_first, hedge_after_s=0.05)
    (hits, missing), seconds = timed_search(remote, QUESTION, "A")
    assert missing == [] and hits
    assert seconds < 1.5                                    # did not wait for the 2 s replica
    assert "shard0a" in router.calls and "shard0b" in router.calls
    assert all(count == 0 for count in remote.in_flight.values())   # the loser was cancelled


def test_a_failing_replica_fails_over_without_waiting_for_the_hedge(retriever, folder, replica_apps):
    healthy, _ = replica_apps
    remote, router = replicated(retriever, folder, {**healthy, "shard0a": broken_app()}, hedge_after_s=10)
    (hits, missing), seconds = timed_search(remote, QUESTION, "A")
    assert missing == [] and hits and seconds < 5
    assert router.calls.count("shard0b") == 1


def test_a_shard_with_every_replica_down_is_missing(retriever, folder, replica_apps):
    healthy, _ = replica_apps
    apps = {**healthy, "shard1a": broken_app(), "shard1b": broken_app()}
    remote, _ = replicated(retriever, folder, apps, hedge_after_s=0.05)
    (hits, missing), _ = timed_search(remote, QUESTION, "A")
    assert missing == [1] and hits


def test_concurrent_searches_spread_over_the_replicas(retriever, folder):
    """The shards answer after 300 ms, so the second search picks while the first is
    still in flight (in-process shards are otherwise done before the second one starts)."""
    stats = load_stats(folder)
    busy = {f"shard{s}{r}": create_app(ShardIndex(folder / f"shard{s}", stats), delay_ms=300)
            for s in range(SHARDS) for r in "ab"}
    remote, router = replicated(retriever, folder, busy, hedge_after_s=10)

    async def two():
        return await asyncio.gather(remote.search(QUESTION, "A"), remote.search(QUESTION, "A"))
    asyncio.run(two())
    assert sorted(router.calls) == ["shard0a", "shard0b", "shard1a", "shard1b"]


def test_hedging_stops_at_its_budget(retriever, folder, replica_apps, monkeypatch):
    """Hedges add load. When most calls are slow, hedging everything would double the
    load exactly when the system is struggling, so hedges are capped to a share of calls."""
    stats = load_stats(folder)
    slow = {f"shard{s}{r}": create_app(ShardIndex(folder / f"shard{s}", stats), delay_ms=100)
            for s in range(SHARDS) for r in "ab"}
    monkeypatch.setattr(config, "HEDGE_BUDGET", 0.25)
    remote, _ = replicated(retriever, folder, slow, hedge_after_s=0.01)

    async def many():
        for _ in range(8):
            await remote.search(QUESTION, "A")
    asyncio.run(many())
    assert remote.calls == 16
    assert remote.hedges <= 0.25 * 16 + 1


# ---- the answer engines on real shards (Task 5) --------------------------------------------
ENGINES = {"plain": run_pipeline, "graph": run_graph}


def engine_on_shards(retriever, folder, apps):
    """A scripted model on real in-process shards: the draft cites the top real hit."""
    top = retriever.search(scripted.QUESTION, "A")[0]["id"]
    scenario = scripted.Scenario([scripted.reply(f"The encoder has six identical layers [{top}]."),
                                  scripted.verdict("pass")], "ok", "answered", ["draft", "check"])
    relay = scripted.ScriptedRelay(scenario)
    relay.retriever, _ = sharded(retriever, folder, apps)
    return relay, scenario


@pytest.mark.parametrize("engine", ENGINES)
def test_both_engines_answer_from_the_shards(retriever, folder, shard_apps, engine):
    relay, scenario = engine_on_shards(retriever, folder, shard_apps)
    status, _, trace = asyncio.run(scripted.run_engine(ENGINES[engine], scenario, relay=relay))
    assert (status, trace["outcome"], trace["retrieval"]["missing_shards"]) == ("ok", "answered", [])
    single = [h["id"] for h in retriever.search(scripted.QUESTION, "A")]
    assert [h["id"] for h in trace["retrieval"]["hits"]] == single


@pytest.mark.parametrize("engine", ENGINES)
def test_a_dead_shard_without_the_answer_still_answers(retriever, folder, shard_apps, engine):
    dead = 1 - shard_of("AIAYN", SHARDS)   # the encoder answer lives on AIAYN's shard
    relay, scenario = engine_on_shards(retriever, folder, {**shard_apps, f"shard{dead}": broken_app()})
    status, _, trace = asyncio.run(scripted.run_engine(ENGINES[engine], scenario, relay=relay))
    assert (status, trace["outcome"], trace["retrieval"]["missing_shards"]) == ("ok", "answered", [dead])


@pytest.mark.parametrize("engine", ENGINES)
def test_no_shard_answering_is_not_a_refusal(retriever, folder, engine):
    apps = {f"shard{s}": broken_app() for s in range(SHARDS)}
    relay, scenario = engine_on_shards(retriever, folder, apps)
    status, text, trace = asyncio.run(scripted.run_engine(ENGINES[engine], scenario, relay=relay))
    assert (status, trace["outcome"], text) == ("error", "shards_missing", TOO_SLOW)
    assert trace["calls"] == []   # no tokens spent
