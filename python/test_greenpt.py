import json

import httpx2 as httpx
import pytest

from langchain_greenpt import chat, embeddings


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "wrong")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://wrong.invalid/v1")
    monkeypatch.delenv("GREENPT_API_KEY", raising=False)


def test_only_dedicated_key():
    for factory in [chat, embeddings]:
        with pytest.raises(ValueError, match="GREENPT_API_KEY"):
            factory()


@pytest.mark.parametrize("model", ["deepseek-v4.1-flash-1214", "glm-5.4"])
def test_chat(monkeypatch, model):
    def send(self, request, **kwargs):
        assert request.method == "POST"
        assert str(request.url) == "https://api.greenpt.ai/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test"
        body = json.loads(request.content)
        assert body["model"] == model and "n" not in body
        assert body["messages"] == [{"role": "user", "content": "ping"}]
        shared = {"model": model, "id": "test", "created": 1}
        usage = {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
        message = {"role": "assistant", "content": "pong"}
        if body.get("stream"):
            assert body["stream_options"]["include_usage"]
            frames = [
                {"choices": [{"index": 0, "delta": message, "finish_reason": "stop"}]},
                {"choices": [], "usage": usage},
            ]
            data = "".join("data: " + json.dumps({**shared, **f}) + "\n\n" for f in frames)
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=data, request=request)
        return httpx.Response(200, request=request, json={**shared, "usage": usage,
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setenv("GREENPT_API_KEY", "test")
    client = chat(model)
    assert client.invoke("ping").content == "pong"
    chunks = list(client.stream("ping"))
    assert "".join(c.content for c in chunks) == "pong"
    assert sum(c.usage_metadata["total_tokens"] for c in chunks if c.usage_metadata) == 3


def test_embed(monkeypatch):
    def send(self, request, **kwargs):
        assert str(request.url) == "https://api.greenpt.ai/v1/embeddings"
        assert request.headers["authorization"] == "Bearer explicit"
        body = json.loads(request.content)
        assert body["model"] == "green-embedding" and body["input"] in ("text", ["text"])
        assert body["encoding_format"] == "float"
        return httpx.Response(200, request=request, json={
            "object": "list", "model": body["model"],
            "data": [{"embedding": [0.2, 0.8], "index": 0, "object": "embedding"}]})

    monkeypatch.setattr(httpx.Client, "send", send)
    assert embeddings(api_key="explicit").embed_query("text") == [0.2, 0.8]
