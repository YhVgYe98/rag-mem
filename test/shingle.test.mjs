import test from "node:test";
import assert from "node:assert/strict";
import { jaccard, normalizeDisplayText, shingles } from "../lib/shingle.mjs";

test("normalizeDisplayText folds width, case and whitespace", () => {
  assert.equal(normalizeDisplayText("  Ａ\n\tB  "), "a b");
});

test("shingles uses code points and keeps short strings", () => {
  assert.deepEqual([...shingles("😀😀", 3)], ["😀😀"]);
  assert.deepEqual([...shingles("a😀b", 2)], ["a😀", "😀b"]);
});

test("jaccard returns a bounded overlap and no evidence for empty sets", () => {
  assert.equal(jaccard(new Set(["a", "b"]), new Set(["b", "c"])), 1 / 3);
  assert.equal(jaccard(new Set(), new Set()), 0);
});
