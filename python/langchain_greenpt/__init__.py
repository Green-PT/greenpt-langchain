"""LangChain clients for GreenPT's EU endpoint."""
import os

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import SecretStr

_BASE = "https://api.greenpt.ai/v1"


def _explicit_key(value: str | SecretStr | None) -> str:
    if isinstance(value, SecretStr):
        value = value.get_secret_value()
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Pass a GreenPT API key. Standalone helpers also accept GREENPT_API_KEY.")
    return value.strip()


def _standalone_key(value: str | None) -> str | None:
    return os.environ.get("GREENPT_API_KEY") if value is None else value


class ChatGreenPT(ChatOpenAI):
    """Fixed EU Chat Completions client for the Langflow model picker."""

    def __init__(
        self, *, model: str, api_key: str | SecretStr | None, streaming: bool = False,
        temperature: float | None = None, max_tokens: int | None = None,
    ) -> None:
        super().__init__(
            model=model, api_key=_explicit_key(api_key), base_url=_BASE,
            streaming=streaming, temperature=temperature, max_tokens=max_tokens,
            use_responses_api=False, stream_usage=True, disabled_params={"n": None},
        )


class GreenPTEmbeddings(OpenAIEmbeddings):
    """Use raw text without an OpenAI tokenizer."""

    def __init__(self, *, model: str, api_key: str | SecretStr | None) -> None:
        super().__init__(
            model=model, api_key=_explicit_key(api_key), base_url=_BASE,
            check_embedding_ctx_length=False, model_kwargs={"encoding_format": "float"},
        )


def chat(model: str = "deepseek-v4.1-flash-1214", *, api_key: str | None = None) -> ChatOpenAI:
    """Create a Chat Completions client, for example chat('glm-5.4')."""
    return ChatGreenPT(model=model, api_key=_standalone_key(api_key))


def embeddings(model: str = "green-embedding", *, api_key: str | None = None) -> OpenAIEmbeddings:
    """Send raw text to GreenPT without applying an OpenAI tokenizer."""
    return GreenPTEmbeddings(model=model, api_key=_standalone_key(api_key))
