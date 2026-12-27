import test from "node:test";
import assert from "node:assert/strict";

process.env.OPENAI_API_KEY = "wrong";
process.env.OPENAI_BASE_URL = "https://wrong.invalid/v1";
delete process.env.GREENPT_API_KEY;
const calls = [];
globalThis.fetch = async (url, init) => {
  const { model, stream, ...rest } = JSON.parse(init.body);
  calls.push({ url: String(url), method: init.method, key: new Headers(init.headers).get("authorization"), model, stream, ...rest });
  if (String(url).endsWith("/embeddings")) {
    return Response.json({ object: "list", model, data: [{ index: 0, object: "embedding", embedding: [0.2, 0.8] }] });
  }
  const message = { role: "assistant", content: "pong" };
  const shared = { id: "test", model, created: 1 };
  const usage = { prompt_tokens: 2, completion_tokens: 1, total_tokens: 3 };
  if (stream) {
    const data = [
      { choices: [{ index: 0, delta: message, finish_reason: "stop" }] },
      { choices: [], usage },
    ].map(f => "data: " + JSON.stringify({ ...shared, ...f }) + "\n\n").join("");
    return new Response(data, { headers: { "content-type": "text/event-stream" } });
  }
  return Response.json({ ...shared, usage, choices: [{ index: 0, message, finish_reason: "stop" }] });
};

const { chat, embeddings } = await import("./index.js");
test("never fall back to OpenAI credentials", () => {
  for (const factory of [chat, embeddings]) assert.throws(() => factory(), /GREENPT_API_KEY/);
});
for (const model of ["deepseek-v4.1-flash-1214", "glm-5.4"]) {
  test(model, async () => {
    process.env.GREENPT_API_KEY = "test";
    const client = chat(model);
    assert.equal((await client.invoke("ping")).content, "pong");
    const chunks = [];
    for await (const chunk of await client.stream("ping")) chunks.push(chunk);
    assert.equal(chunks.map(c => c.content).join(""), "pong");
    assert.equal(chunks.reduce((n, c) => n + (c.usage_metadata?.total_tokens ?? 0), 0), 3);
    for (const call of calls.splice(0)) {
      assert.equal(call.url, "https://api.greenpt.ai/v1/chat/completions");
      assert.equal(call.method, "POST");
      assert.equal(call.key, "Bearer test");
      assert.equal(call.model, model);
      assert.equal(call.n, undefined);
      assert.deepEqual(call.messages, [{ role: "user", content: "ping" }]);
      if (call.stream) assert.ok(call.stream_options.include_usage);
    }
  });
}
test("embed plain text", async () => {
  const vector = await embeddings(undefined, "explicit").embedQuery("text");
  assert.deepEqual(vector, [0.2, 0.8]);
  const call = calls.at(-1);
  assert.equal(call.url, "https://api.greenpt.ai/v1/embeddings");
  assert.equal(call.model, "green-embedding");
  assert.equal(call.key, "Bearer explicit");
  assert.equal(call.encoding_format, "float");
  assert.deepEqual([call.input].flat(), ["text"]);
});
