# GreenPT for LangChain.js

Install with `npm ci` in this folder and run `npm test`. The tests replace fetch before loading the SDK. Use the local package with `npm install /path/to/langchain-js` and provide `GREENPT_API_KEY` through your application’s secret manager.

```js
import { chat, embeddings } from "langchain-greenpt";

console.log((await chat("deepseek-v4.1-flash-1214").invoke("What is a cache hit?")).content);
for await (const chunk of await chat("glm-5.4").stream("Explain retrieval.")) {
  process.stdout.write(chunk.content);
}
console.log((await embeddings().embedQuery("search text")).length);
```

Examples consume allowance or credits on the EU endpoint `https://api.greenpt.ai/v1`. The DeepSeek snapshot accepts Pro Max plan keys and API credits. GLM-5.4 and embeddings need API credits. Check [model access](https://docs.greenpt.ai/models).
