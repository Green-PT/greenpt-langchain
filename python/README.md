# GreenPT for LangChain Python

Use `python -m pip install .` in this directory. Set `GREENPT_API_KEY` through your application’s secret manager.

```python
from langchain_greenpt import chat, embeddings

client = chat("deepseek-v4.1-flash-1214")
print(client.invoke("Explain a cache hit in one sentence.").content)

for chunk in chat("glm-5.4").stream("What is retrieval?"):
    print(chunk.content, end="", flush=True)

print(len(embeddings().embed_query("search text")))
```

These requests consume your allowance or credits. This integration uses the EU base URL `https://api.greenpt.ai/v1`. The DeepSeek snapshot accepts a Pro Max plan key or an API credit key. GLM-5.4 and embeddings need API credits. Verify access at [Models](https://docs.greenpt.ai/models).

For offline tests install `python -m pip install ".[test]"` and run `python -m pytest -q`. The test suite intercepts HTTP requests locally.

## Langflow

This package contains a [provider extension](https://docs.langflow.org/extensions-manifest#providers) for Langflow. You can install it from source without publishing a package. In a Langflow environment using LFX 1.14.1, run `python -m pip install .` from this directory and restart Langflow.

1. In **Model Providers**, choose **GreenPT** and save your GreenPT API key as a credential. Validation requests the EU [model list](https://docs.greenpt.ai/models) without sending a prompt.
2. Select `deepseek-v4.1-flash-1214` or `glm-5.4` in a Language Model component, or select `green-embedding` in an Embedding Model component.

On shared servers, use per-user credentials and leave `GREENPT_API_KEY` unset in the host environment. LFX can resolve environment variables before it calls a provider. The provider classes require an explicit credential. Only the standalone `chat()` and `embeddings()` helpers look up `GREENPT_API_KEY` themselves.

The catalog is static. A listed model may require a different key. LFX checks a chat model when validating the provider, so successful validation alone does not establish embedding access. Executing a flow can consume credits.

For offline checks in a clean Python 3.13 environment, install `python -m pip install ".[test]" "lfx==1.14.1"` and run `python -m pytest -q`. Tests exercise extension discovery, selectors with simulated user settings, and mocked HTTP requests.
