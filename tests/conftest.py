"""Tests run on a small fixed corpus (the three original papers, in tests/data),
never on the full downloaded one: fast, and the same on every machine."""
from pathlib import Path

import fakeredis
import pytest

from groundswell import config
from groundswell.corpus import load_corpus

TEST_DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="session", autouse=True)
def small_corpus():
    patch = pytest.MonkeyPatch()
    patch.setattr(config, "DATA_DIR", TEST_DATA)
    patch.setattr(config, "CORPUS_JSON", TEST_DATA / "corpus.json")
    load_corpus.cache_clear()
    yield
    patch.undo()
    load_corpus.cache_clear()


@pytest.fixture
async def redis():
    """A private in-process Redis per test (fakeredis): what several workers would share."""
    client = fakeredis.FakeAsyncRedis(decode_responses=True)
    yield client
    await client.aclose()
