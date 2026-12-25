import test from "node:test";
import assert from "node:assert/strict";
import { fitPairTexts } from "../lib/engine.mjs";

// Character-level tokenizer stub: enough to exercise the budget math without
// loading the 315 MB BPE vocabulary.
const fakeTokenizer = {
  async encode(text) { return { getIds: () => Array.from(String(text), (c) => c.charCodeAt(0)) }; },
  async decode(ids) { return String.fromCharCode(...ids); },
};

test("short query leaves the passage most of the window", async () => {
  const passage = "p".repeat(1000);
  const [query, fitted] = await fitPairTexts(fakeTokenizer, "short q", passage, { queryMaxTokens: 96, maxTokens: 256 });
  assert.equal(query, "short q");
  assert.equal(fitted.length, 256 - 7 - 4);
});

test("long query is capped and the passage still enters the pair", async () => {
  const query = "q".repeat(2000);
  const passage = "p".repeat(1000);
  const [fittedQuery, fittedPassage] = await fitPairTexts(fakeTokenizer, query, passage, { queryMaxTokens: 96, maxTokens: 256 });
  assert.equal(fittedQuery.length, 97); // 48 head + newline + 48 tail
  assert.equal(fittedPassage.length, 256 - 96 - 4);
  assert.ok(fittedPassage.length >= 32);
});

test("an empty query still reserves passage room", async () => {
  const [query, passage] = await fitPairTexts(fakeTokenizer, "", "abc", { queryMaxTokens: 96, maxTokens: 256 });
  assert.equal(query, "");
  assert.equal(passage, "abc");
});
