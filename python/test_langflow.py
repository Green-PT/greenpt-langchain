"""Install the wheel before running these tests so LFX can discover the manifest."""
from importlib.metadata import distribution
from unittest.mock import AsyncMock
from uuid import UUID

import httpx2 as httpx
import pytest
from pydantic import SecretStr

pytest.importorskip("lfx")
from lfx.base.models import provider_registry
from lfx.base.models import unified_models as models
from lfx.base.models.unified_models import model_catalog
from lfx.extension import load_extension
from lfx.extension.discovery import discover_installed_extensions

DEEPSEEK = "deepseek-v4.1-flash-1214"
GLM = "glm-5.4"


@pytest.fixture(scope="module", autouse=True)
def register_provider():
    installed, errors = discover_installed_extensions(distributions=[distribution("langchain-greenpt")])
    assert not errors and len(installed) == 1
    result = load_extension(installed[0].extension_root)
    assert result.ok and not result.warnings, (result.errors, result.warnings)
    assert provider_registry.provider_id_for("GreenPT") == "greenpt"
    provider_registry.validate_registered_provider_catalogs(["GreenPT"])


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.delenv("GREENPT_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "wrong")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://wrong.invalid/v1")


def test_catalog(monkeypatch):
    # Standalone LFX has no Langflow database. Simulate one enabled provider.
    user = UUID(int=1)
    monkeypatch.setattr(model_catalog, "_fetch_enabled_providers_for_user", AsyncMock(return_value={"GreenPT"}))
    monkeypatch.setattr(model_catalog, "_get_model_status", AsyncMock(return_value=(set(), set())))
    chat = models.get_language_model_options(user_id=user, tool_calling=True)
    embed = models.get_embedding_model_options(user_id=user)
    assert {row["name"] for row in chat if row["provider"] == "GreenPT"} == {DEEPSEEK, GLM}
    assert [row["name"] for row in embed if row["provider"] == "GreenPT"] == ["green-embedding"]
    assert models.get_model_provider_variable_mapping()["GreenPT"] == "GREENPT_API_KEY"


@pytest.mark.parametrize("model", [DEEPSEEK, GLM])
def test_chat(model):
    selected = [{"name": model, "provider": "GreenPT"}]
    with pytest.raises(ValueError, match="GreenPT"):
        models.get_llm(selected, user_id=None)
    chat = models.get_llm(selected, user_id=None, api_key=SecretStr("test-key"), stream=True)
    assert chat.openai_api_base == "https://api.greenpt.ai/v1"
    assert chat.openai_api_key.get_secret_value() == "test-key"
    assert chat.model_name == model and chat.streaming and chat.stream_usage


def test_embeddings():
    selected = [{"name": "green-embedding", "provider": "GreenPT"}]
    client = models.get_embeddings(selected, api_key="test-key").embeddings
    assert client.openai_api_base == "https://api.greenpt.ai/v1"
    assert client.openai_api_key.get_secret_value() == "test-key"
    assert client.model == "green-embedding"
    assert not client.check_embedding_ctx_length


def test_plan_access(monkeypatch):
    def send(self, request, **kwargs):
        assert request.method == "GET" and str(request.url) == "https://api.greenpt.ai/v1/models"
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(200, request=request, json={"object": "list", "data": [{"id": DEEPSEEK}]})

    monkeypatch.setattr(httpx.Client, "send", send)
    variables = {"GREENPT_API_KEY": SecretStr("test-key")}
    models.validate_model_provider_key("GreenPT", variables, DEEPSEEK)
    with pytest.raises(ValueError, match="unavailable"):
        models.validate_model_provider_key("GreenPT", variables, GLM)


def test_failed_validation_redacts_response(monkeypatch):
    def send(self, request, **kwargs):
        return httpx.Response(401, request=request, json={"error": {"message": "test-key"}})

    monkeypatch.setattr(httpx.Client, "send", send)
    with pytest.raises(ValueError, match="Unable to retrieve") as failure:
        models.validate_model_provider_key("GreenPT", {"GREENPT_API_KEY": "test-key"}, DEEPSEEK)
    assert "test-key" not in str(failure.value)


def test_explicit_and_standalone_credentials(monkeypatch):
    from langchain_greenpt import ChatGreenPT, GreenPTEmbeddings, chat, embeddings

    monkeypatch.setenv("GREENPT_API_KEY", "host-default")
    for cls, model in [(ChatGreenPT, DEEPSEEK), (GreenPTEmbeddings, "green-embedding")]:
        for missing in (None, " ", SecretStr(" ")):
            with pytest.raises(ValueError, match="GreenPT"):
                cls(model=model, api_key=missing)
        configured = cls(model=model, api_key=SecretStr(" user-value "))
        assert configured.openai_api_key.get_secret_value() == "user-value"
    for helper in (chat, embeddings):
        assert helper().openai_api_key.get_secret_value() == "host-default"
        assert helper(api_key="user-value").openai_api_key.get_secret_value() == "user-value"
        with pytest.raises(ValueError, match="GreenPT"):
            helper(api_key=" ")


def test_lfx_respects_request_isolation(monkeypatch):
    from lfx.services.variable.request_scope import activate_no_env_fallback, reset_no_env_fallback

    monkeypatch.setenv("GREENPT_API_KEY", "host-default")
    token = activate_no_env_fallback(disabled=True)
    try:
        for factory, name in [(models.get_llm, DEEPSEEK), (models.get_embeddings, "green-embedding")]:
            with pytest.raises(ValueError, match="GreenPT"):
                factory([{"name": name, "provider": "GreenPT"}], user_id=None, api_key=None)
    finally:
        reset_no_env_fallback(token)
