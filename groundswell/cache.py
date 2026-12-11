"""Shared state every worker reads through Redis: cached answers and the index version.

Cache: exact match on the normalised question. A repeated question costs no model
tokens and no queue slot. The key holds the retrieval setting and the index version,
so a new index never serves an answer built from the old one: flipping the version
retires every old entry at once, and the TTL clears them out.

Index version: a new index loads beside the old one (new shard processes), its
replica list is written, and only then does the version key move. Workers read the
key per job, so the switch needs no restart and no downtime.
"""
import hashlib
import json
import re

from groundswell import config

PREFIX = config.REDIS_PREFIX


def normalise(question: str) -> str:
    """Same question typed differently -> same key. Only case, spacing and the end
    punctuation go: any word could change the meaning, so words stay."""
    question = re.sub(r"\s+", " ", question.strip().lower())
    return question.rstrip("?!. ")


class AnswerCache:
    def __init__(self, redis, ttl_s: int = config.CACHE_TTL_S):
        self.redis = redis
        self.ttl_s = ttl_s

    @staticmethod
    def key(question: str, setting: str, version: int) -> str:
        digest = hashlib.sha256(normalise(question).encode()).hexdigest()[:32]
        return f"{PREFIX}cache:v{version}:{setting}:{digest}"

    async def get(self, question: str, setting: str, version: int) -> dict | None:
        cached = await self.redis.get(self.key(question, setting, version))
        return json.loads(cached) if cached else None

    async def put(self, question: str, setting: str, version: int, reply: dict):
        await self.redis.set(self.key(question, setting, version), json.dumps(reply), ex=self.ttl_s)


class IndexVersion:
    def __init__(self, redis):
        self.redis = redis

    async def current(self) -> int:
        version = await self.redis.get(f"{PREFIX}index:version")
        return int(version) if version else config.INDEX_VERSION

    async def replicas(self, version: int) -> list[list[str]] | None:
        listed = await self.redis.get(f"{PREFIX}index:replicas:v{version}")
        return json.loads(listed) if listed else None

    async def flip(self, version: int, replicas: list[list[str]]):
        # Order matters: a worker that sees the new version must find its shards.
        await self.redis.set(f"{PREFIX}index:replicas:v{version}", json.dumps(replicas))
        await self.redis.set(f"{PREFIX}index:version", version)
