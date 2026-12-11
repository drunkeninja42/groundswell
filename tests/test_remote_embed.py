import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from groundswell import answer_worker, config
from groundswell.embed_service import MicroBatcher, create_app, query_model
from groundswell.remote_embed import RemoteEmbedder

QUESTION = "What is the ratio loss in dynamic chunking?"


def reply_with(status: int, body: dict) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(status, json=body)))


def test_remote_embedder_returns_the_service_vector():
    embedder = RemoteEmbedder("http://embed", client=reply_with(200, {"vector": [0.1, 0.2]}))
    vector = next(iter(embedder.query_embed([QUESTION])))
    assert vector.dtype == np.float32
    assert np.allclose(vector, [0.1, 0.2])


def test_remote_embedder_raises_on_a_failed_call():
    """The job then stays unacknowledged and is retried, like any other worker failure."""
    embedder = RemoteEmbedder("http://embed", client=reply_with(500, {"detail": "boom"}))
    with pytest.raises(httpx.HTTPStatusError):
        next(iter(embedder.query_embed([QUESTION])))


def test_remote_embedder_matches_the_local_model():
    """Through the real embedding-service app: same model, so the same vector."""
    model = query_model()
    with TestClient(create_app(MicroBatcher(model))) as client:
        remote = next(iter(RemoteEmbedder(str(client.base_url), client=client).query_embed([QUESTION])))
    local = model([QUESTION])[0]
    assert np.dot(remote, local) / (np.linalg.norm(remote) * np.linalg.norm(local)) > 0.9999


def test_worker_with_an_embed_url_loads_no_embedder(monkeypatch):
    monkeypatch.setattr(answer_worker, "TextCrossEncoder", lambda name: f"reranker:{name}")
    embedder, reranker = answer_worker.load_models("http://127.0.0.1:8095")
    assert isinstance(embedder, RemoteEmbedder)
    assert reranker == f"reranker:{config.RERANK_MODEL}"
