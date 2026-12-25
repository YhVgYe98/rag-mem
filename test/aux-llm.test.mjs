import test from "node:test";
import assert from "node:assert/strict";
import { callLlmText } from "../lib/aux-llm.mjs";

test("callLlmText forwards route, budget, source, and assembles text", async () => {
  const calls = [];
  const llm = {
    async prepareCall(config, signal, controls) {
      calls.push({ config, signal, controls });
      return {
        config: { temperature: 0 },
        async *stream(options) {
          assert.equal(options.system, "sys");
          assert.equal(options.sessionId, "s1");
          assert.equal(options.messages[0].source.kind, "rag-mem-review");
          yield { type: "text-delta", index: 0, text: "hello " };
          yield { type: "text-delta", index: 0, text: "world" };
        },
      };
    },
  };
  const result = await callLlmText({
    llm,
    route: { provider: "p", model: "m", reasoningEffort: "low" },
    system: "sys",
    prompt: "prompt",
    maxTokens: 123,
    timeoutMs: 5000,
    sessionId: "s1",
    sourceKind: "rag-mem-review",
  });
  assert.equal(result.text, "hello world");
  assert.equal(result.model, "m");
  assert.equal(calls[0].config.provider, "p");
  assert.equal(calls[0].config.model, "m");
  assert.equal(calls[0].config.reasoningEffort, "low");
  assert.equal(calls[0].config.maxTokens, 123);
  assert.equal(typeof calls[0].controls, "function");
});

test("callLlmText turns error and max-token finish chunks into failures", async () => {
  const llmWith = (reason) => ({
    async prepareCall() {
      return {
        config: {},
        async *stream() {
          if (reason.kind === "max-tokens") yield { type: "text-delta", index: 0, text: '{"labels":[' };
          yield { type: "finish", reason };
        },
      };
    },
  });
  await assert.rejects(
    () => callLlmText({ llm: llmWith({ kind: "error", failure: { message: "provider exploded", code: "PROVIDER_ERROR" } }), route: { provider: "p", model: "m" }, system: "s", prompt: "p" }),
    /provider exploded/,
  );
  await assert.rejects(
    () => callLlmText({ llm: llmWith({ kind: "max-tokens" }), route: { provider: "p", model: "m" }, system: "s", prompt: "p" }),
    (err) => {
      assert.equal(err.code, "AUX_MAX_TOKENS");
      assert.match(err.message, /truncated at maxTokens/);
      return true;
    },
  );
});

test("callLlmText rejects without an llm service or route", async () => {
  await assert.rejects(() => callLlmText({ route: { provider: "p", model: "m" }, system: "s", prompt: "p" }), /llm service unavailable/);
  await assert.rejects(() => callLlmText({ llm: { prepareCall() {} }, route: {}, system: "s", prompt: "p" }), /route unavailable/);
});
