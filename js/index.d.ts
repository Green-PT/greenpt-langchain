import type { ChatOpenAI, OpenAIEmbeddings } from "@langchain/openai";
export declare function chat(model?: string, apiKey?: string): ChatOpenAI;
export declare function embeddings(model?: string, apiKey?: string): OpenAIEmbeddings;
