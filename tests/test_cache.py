"""Exact-match answer cache and the index version every worker reads."""
from groundswell import config
from groundswell.cache import AnswerCache, IndexVersion, normalise

REPLY = {"status": "ok", "reply": "BM25 ranks by term frequency (Paper, p. 3)."}
SHARDS_V2 = [["http://127.0.0.1:8200", "http://127.0.0.1:8201"], ["http://127.0.0.1:8202"]]


def test_normalise_ignores_case_spacing_and_end_punctuation():
    assert normalise("  What is   BM25? ") == normalise("what is bm25") == "what is bm25"
    assert normalise("What is BM25?!.") == "what is bm25"


def test_normalise_keeps_words_that_change_the_meaning():
    assert normalise("What is BM25?") != normalise("What is not BM25?")


async def test_same_question_differently_typed_is_a_hit(redis):
    cache = AnswerCache(redis)
    await cache.put("What is BM25?", "A", 1, REPLY)
    assert await cache.get("  what is bm25 ", "A", 1) == REPLY


async def test_another_setting_or_version_is_a_miss(redis):
    cache = AnswerCache(redis)
    await cache.put("What is BM25?", "A", 1, REPLY)
    assert await cache.get("What is BM25?", "C", 1) is None
    assert await cache.get("What is BM25?", "A", 2) is None


async def test_entries_expire(redis):
    cache = AnswerCache(redis, ttl_s=120)
    await cache.put("What is BM25?", "A", 1, REPLY)
    keys = await redis.keys(f"{config.REDIS_PREFIX}cache:*")
    assert len(keys) == 1
    assert 0 < await redis.ttl(keys[0]) <= 120


async def test_version_starts_at_the_configured_one(redis):
    assert await IndexVersion(redis).current() == config.INDEX_VERSION


async def test_a_flip_moves_every_reader_to_the_new_version(redis):
    writer, reader = IndexVersion(redis), IndexVersion(redis)
    await writer.flip(2, SHARDS_V2)
    assert await reader.current() == 2
    assert await reader.replicas(2) == SHARDS_V2


async def test_a_flip_retires_answers_cached_for_the_old_version(redis):
    cache, versions = AnswerCache(redis), IndexVersion(redis)
    await cache.put("What is BM25?", "A", await versions.current(), REPLY)
    await versions.flip(2, SHARDS_V2)
    assert await cache.get("What is BM25?", "A", await versions.current()) is None


async def test_replicas_are_written_before_the_version_moves(redis):
    # A reader that sees the new version must also find its shard list.
    seen = []
    original_set = redis.set

    async def watching_set(key, value, *args, **kwargs):
        seen.append(key)
        return await original_set(key, value, *args, **kwargs)

    redis.set = watching_set
    await IndexVersion(redis).flip(2, SHARDS_V2)
    assert seen == [f"{config.REDIS_PREFIX}index:replicas:v2", f"{config.REDIS_PREFIX}index:version"]


async def test_unknown_version_has_no_replicas(redis):
    assert await IndexVersion(redis).replicas(7) is None
