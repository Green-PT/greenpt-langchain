# GreenPT for LangChain

Use the [Python](python/README.md) or [JavaScript](js/README.md) helper to connect LangChain to GreenPT's EU endpoint. Both use Chat Completions, accept a dedicated `GREENPT_API_KEY` and support text embeddings.

| Task | Model ID | Key |
| --- | --- | --- |
| Chat with DeepSeek V4.1 Flash 1214 | `deepseek-v4.1-flash-1214` | Pro Max or API credits |
| Chat with GLM-5.4 | `glm-5.4` | API credits |
| Embed text | `green-embedding` | API credits |

Clone the repository and follow the language-specific installation steps above. See [model access](https://docs.greenpt.ai/models) and [pricing](https://docs.greenpt.ai/pricing) before running the examples. The tests use simulated HTTP responses.

The Python package also adds [GreenPT to Langflow’s model selectors](python/README.md#langflow) for chat and embeddings.

Maintained by GreenPT. Development and testing included AI assistance.
