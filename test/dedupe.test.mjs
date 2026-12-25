import test from "node:test";
import assert from "node:assert/strict";
import { dedupeItems, filterAvoidedTexts, normalizeText } from "../lib/retrieval.mjs";

const item = (text, id = text.slice(0, 8)) => ({ turn_id: id, text });

test("normalizeText collapses whitespace", () => {
  assert.equal(normalizeText("  a\n\nb\t c "), "a b c");
});

test("dedupeItems keeps the first of exact duplicates", () => {
  const items = [item("hello world", 1), item("hello   world\n", 2), item("different", 3)];
  const out = dedupeItems(items);
  assert.deepEqual(out.map((i) => i.turn_id), [1, 3]);
});

test("dedupeItems collapses near-identical passages", () => {
  const base = "memory plugin keeps an append-only copy of the harness history and indexes it".repeat(10);
  const variant = base.slice(0, 200) + "X" + base.slice(201);
  const out = dedupeItems([item(base, 1), item(variant, 2), item("unrelated", 3)]);
  assert.deepEqual(out.map((i) => i.turn_id), [1, 3]);
});

test("dedupeItems keeps genuinely different passages", () => {
  const items = [item("alpha ".repeat(100), 1), item("beta ".repeat(100), 2), item("gamma ".repeat(100), 3)];
  assert.equal(dedupeItems(items).length, 3);
});

test("dedupeItems stops at k", () => {
  const items = [item("one"), item("two"), item("three")];
  assert.deepEqual(dedupeItems(items, { k: 2 }).map((i) => i.turn_id), ["one", "two"]);
});

test("dedupeItems drops empty texts", () => {
  const out = dedupeItems([item("", "e"), item("x", "x")]);
  assert.deepEqual(out.map((i) => i.turn_id), ["x"]);
});

test("dedupeItems can avoid passages the session already saw", () => {
  const base = "memory plugin keeps an append-only copy of the harness history and indexes it".repeat(10);
  const out = dedupeItems([item(base, 1), item("unrelated", 3)], { avoidTexts: [base] });
  assert.deepEqual(out.map((i) => i.turn_id), [3]);
});

test("filterAvoidedTexts drops already-seen text but keeps fresh near duplicates", () => {
  const base = "memory plugin keeps an append-only copy of the harness history and indexes it".repeat(10);
  const variant = base.slice(0, 200) + "X" + base.slice(201);
  const items = [item(base, 1), item(variant, 2), item("unrelated", 3)];
  assert.deepEqual(filterAvoidedTexts(items, { avoidTexts: ["something else entirely"] }).map((i) => i.turn_id), [1, 2, 3]);
  assert.deepEqual(filterAvoidedTexts(items, { avoidTexts: [base] }).map((i) => i.turn_id), [3]);
  assert.deepEqual(filterAvoidedTexts([item("", "e"), item("x", "x")]).map((i) => i.turn_id), ["x"]);
});

test("dedupeItems similarity 1 only drops exact copies", () => {
  const base = "same words repeated many times to make shingles overlap ".repeat(20);
  const variant = base + "and one extra clause";
  const out = dedupeItems([item(base, 1), item(variant, 2)], { similarity: 1 });
  assert.equal(out.length, 2);
});

test("dedupeItems keeps distinct passages shorter than one shingle", () => {
  const out = dedupeItems([item("ab", 1), item("ac", 2)]);
  assert.deepEqual(out.map((i) => i.turn_id), [1, 2]);
});

test("dedupeItems rejects non-arrays", () => {
  assert.throws(() => dedupeItems(null), TypeError);
});
