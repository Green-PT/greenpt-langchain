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
