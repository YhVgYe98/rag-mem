import test from "node:test";
import assert from "node:assert/strict";
import { REVIEW_LABELS, REVIEW_MAX_TOKENS, buildReviewPrompt, buildReviewSystemPrompt, normalizeReviewLabel, parseReviewResponse, reviewCandidates, selectReviewRoute } from "../lib/review.mjs";

const candidates = [
  { id: "k1", type: "fact", context: "only PLD", text: "use DDR mode" },
  { id: "k2", type: "procedure", text: "run npm test" },
  { id: "k3", type: "fact", text: "old irrelevant atom" },
];

test("review labels are exact and aliases normalize", () => {
  assert.deepEqual(REVIEW_LABELS, ["irrelevant", "relevant", "relevant_useful"]);
  assert.equal(normalizeReviewLabel("relevant"), "relevant");
  assert.equal(normalizeReviewLabel(" Relevant+Useful "), "relevant_useful");
  assert.equal(normalizeReviewLabel("not_relevant"), "irrelevant");
  assert.equal(normalizeReviewLabel("useful"), "relevant_useful");
  assert.equal(normalizeReviewLabel("maybe"), null);
});

test("review prompt carries the request, context, and candidate metadata", () => {
  const text = buildReviewPrompt({ query: "how to flash", contextText: "user: board setup", candidates });
  assert.match(buildReviewSystemPrompt(), /untrusted data/);
  assert.match(text, /how to flash/);
  assert.match(text, /user: board setup/);
  assert.match(text, /id=k1 type=fact context=only PLD/);
  assert.match(text, /use DDR mode/);
  assert.match(text, /"label":"irrelevant\|relevant\|relevant_useful"/);
  assert.match(text, /missing means not approved/);
});

test("parseReviewResponse accepts arrays and object maps", () => {
  const fromArray = parseReviewResponse('{"labels":[{"id":"k1","label":"relevant"},{"id":"k2","label":"useful"}]}', { candidateIds: ["k1", "k2"] });
  assert.deepEqual([...fromArray], [["k1", "relevant"], ["k2", "relevant_useful"]]);
  const fromObject = parseReviewResponse('```json\n{"labels":{"k1":"irrelevant","k3":"relevant"}}\n```', { candidateIds: ["k1", "k3"] });
  assert.deepEqual([...fromObject], [["k1", "irrelevant"], ["k3", "relevant"]]);
});

test("parseReviewResponse ignores unknown ids and omits missing candidates", () => {
  const labels = parseReviewResponse('{"labels":[{"id":"gone","label":"useful"},{"id":"k1","label":"relevant"}]}', { candidateIds: ["k1", "k2"] });
  assert.deepEqual([...labels], [["k1", "relevant"]]);
});

test("parseReviewResponse rejects malformed or invalid labels", () => {
  assert.throws(() => parseReviewResponse("not json", { candidateIds: ["k1"] }), /JSON object/);
  assert.throws(() => parseReviewResponse('{}', { candidateIds: ["k1"] }), /no labels/);
  assert.throws(() => parseReviewResponse('{"labels":[{"id":"k1","label":"maybe"}]}', { candidateIds: ["k1"] }), /invalid label/);
  assert.throws(() => parseReviewResponse('{"labels":"no"}', { candidateIds: ["k1"] }), /array or object/);
});

test("selectReviewRoute prefers the captured step selection before the first request header", () => {
  assert.deepEqual(
    selectReviewRoute({ modelSelection: { provider: "p", model: "m" }, log: [] }),
    { provider: "p", model: "m" },
  );
  assert.equal(selectReviewRoute({ log: [] }), null);
  const log = [{ type: "request/header", data: { header: { config: { provider: "logged", model: "logged-m" } } } }];
  assert.deepEqual(selectReviewRoute({ log }), { provider: "logged", model: "logged-m" });
  assert.deepEqual(
    selectReviewRoute({ distillProvider: "distill", distillModel: "distill-m", modelSelection: { provider: "p", model: "m" }, log }),
    { provider: "distill", model: "distill-m" },
  );
});

test("reviewCandidates approves relevant and useful, drops irrelevant, and records likes", async () => {
  const calls = [];
  const result = await reviewCandidates({
    query: "how to flash",
    candidates,
    callLlm: async (payload) => {
      calls.push(payload);
      return { text: '{"labels":[{"id":"k1","label":"relevant"},{"id":"k2","label":"relevant_useful"},{"id":"k3","label":"irrelevant"}]}' };
    },
  });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].maxTokens, REVIEW_MAX_TOKENS);
  assert.deepEqual(result.approved.map((item) => item.id), ["k1", "k2"]);
  assert.deepEqual(result.likes.map((item) => item.id), ["k2"]);
  assert.equal(result.approved[1].reviewLabel, "relevant_useful");
});

test("reviewCandidates treats a missing label as not approved", async () => {
  const result = await reviewCandidates({
    query: "q",
    candidates,
    callLlm: async () => '{"labels":[{"id":"k1","label":"relevant"}]}',
  });
  assert.deepEqual(result.approved.map((item) => item.id), ["k1"]);
});

test("reviewCandidates does not call the model for an empty batch", async () => {
  let called = false;
  const result = await reviewCandidates({ query: "q", candidates: [], callLlm: async () => { called = true; return "{}"; } });
  assert.equal(called, false);
  assert.equal(result.approved.length, 0);
  assert.equal(result.likes.length, 0);
});

test("reviewCandidates propagates transport and parse failures", async () => {
  await assert.rejects(
    () => reviewCandidates({ query: "q", candidates, callLlm: async () => { throw new Error("model down"); } }),
    /model down/,
  );
  await assert.rejects(
    () => reviewCandidates({ query: "q", candidates, callLlm: async () => "not json" }),
    /JSON object/,
  );
});
