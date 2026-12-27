"""Langflow provider hooks. Importing the catalog never contacts the API."""

from openai import APIError, OpenAI

from . import _BASE, _explicit_key


def catalog() -> list[dict]:
    chat = dict(model_type="llm", default=True, tool_calling=True, reasoning=True)
    return [
        {"name": "deepseek-v4.1-flash-1214", **chat},
        {"name": "glm-5.4", **chat},
        {"name": "green-embedding", "model_type": "embeddings", "default": True},
    ]


def validate_key(provider: str, variables: dict, model: str | None) -> None:
    """Check the account's model list without submitting a prompt."""
    key = _explicit_key(variables.get("GREENPT_API_KEY"))
    try:
        with OpenAI(api_key=key, base_url=_BASE, timeout=10, max_retries=0) as client:
            available = {item.id for item in client.models.list()}
    except APIError:
        raise ValueError("Unable to retrieve the GreenPT model list.") from None
    if not available or (model and model not in available):
        raise ValueError("The selected model is unavailable for this GreenPT key.")
