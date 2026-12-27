"""LangChain clients for GreenPT's EU endpoint."""
import os

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

_BASE = "https://api.greenpt.ai/v1"


def _key(value: str | None) -> str:
    key = (os.environ.get("GREENPT_API_KEY", "") if value is None else value).strip()
    if not key:
        raise ValueError("Set GREENPT_API_KEY or pass api_key")
    return key


def chat(model: str = "deepseek-v4.1-flash-1214", *, api_key: str | None = None) -> ChatOpenAI:
    """Create a Chat Completions client, for example chat('glm-5.4')."""
    return ChatOpenAI(model=model, api_key=_key(api_key), base_url=_BASE,
                      use_responses_api=False, stream_usage=True, disabled_params={"n": None})


def embeddings(model: str = "green-embedding", *, api_key: str | None = None) -> OpenAIEmbeddings:
    """Send raw text to GreenPT without applying an OpenAI tokenizer."""
    return OpenAIEmbeddings(model=model, api_key=_key(api_key), base_url=_BASE,
                            check_embedding_ctx_length=False, model_kwargs={"encoding_format": "float"})
