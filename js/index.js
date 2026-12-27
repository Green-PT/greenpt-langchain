import { ChatOpenAI, OpenAIEmbeddings } from "@langchain/openai";

function options(model, apiKey = process.env.GREENPT_API_KEY) {
  if (!apiKey?.trim()) throw new Error("Set GREENPT_API_KEY or pass apiKey");
  return { model, apiKey: apiKey.trim(), configuration: { baseURL: "https://api.greenpt.ai/v1" } };
}

export function chat(model = "deepseek-v4.1-flash-1214", apiKey) {
  return new ChatOpenAI({ ...options(model, apiKey), useResponsesApi: false, streamUsage: true });
}

export function embeddings(model = "green-embedding", apiKey) {
  return new OpenAIEmbeddings({ ...options(model, apiKey), encodingFormat: "float" });
}
