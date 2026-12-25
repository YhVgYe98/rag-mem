import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { openStore } from "../lib/store.mjs";
import { insertKnowledge } from "../lib/knowledge.mjs";
import {
  knowledgeLikeWeight,
  listKnowledgeLikes,
  listKnowledgeReview,
  recordKnowledgeLike,
  recordKnowledgeReview,
  startupKnowledge,
} from "../lib/knowledge-feedback.mjs";

function makeStore(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-feedback-"));
  const db = openStore(path.join(dir, "memory.db"));
  t.after(() => {
    db.close();
    fs.rmSync(dir, { recursive: true, force: true });
  });
  return db;
}

const DAY = 86400000;
const NOW = Date.UTC(2026, 10, 30, 12);

test("likes and reviews round-trip with source and timestamps", (t) => {
  const db = makeStore(t);
  const { id } = insertKnowledge(db, { scope: "--p--", text: "use pnpm", type: "fact" });
  recordKnowledgeLike(db, { knowledgeId: id, sessionId: "s1", source: "manual", ts: NOW });
  recordKnowledgeReview(db, { knowledgeId: id, sessionId: "s1", source: "manual", label: "relevant_useful", query: "install", model: "m" });
  const likes = listKnowledgeLikes(db);
  assert.equal(likes.length, 1);
  assert.equal(likes[0].knowledgeId, id);
  assert.equal(likes[0].source, "manual");
  assert.equal(likes[0].ts, NOW);
  const reviews = listKnowledgeReview(db);
  assert.equal(reviews.length, 1);
  assert.equal(reviews[0].label, "relevant_useful");
  assert.equal(reviews[0].query, "install");
  assert.equal(reviews[0].model, "m");
  assert.throws(() => recordKnowledgeLike(db, {}), /knowledgeId is required/);
});

test("like weight halves per half-life, never decays for future timestamps, and disables at zero", () => {
  assert.equal(knowledgeLikeWeight(NOW, NOW, 30), 1);
  assert.equal(knowledgeLikeWeight(NOW - 30 * DAY, NOW, 30), 0.5);
  assert.equal(knowledgeLikeWeight(NOW - 60 * DAY, NOW, 30), 0.25);
  assert.equal(knowledgeLikeWeight(NOW + DAY, NOW, 30), 1);
  assert.equal(knowledgeLikeWeight(NOW - 1000 * DAY, NOW, 0), 1);
  assert.equal(knowledgeLikeWeight("bad", NOW, 30), 0);
});

test("startupKnowledge ranks decayed likes before cold-start importance", (t) => {
  const db = makeStore(t);
  const cold = insertKnowledge(db, { scope: "--p--", text: "cold important", importance: 3, now: NOW - 40 * DAY });
  const liked = insertKnowledge(db, { scope: "--p--", text: "liked atom", importance: 1, now: NOW - 40 * DAY });
  const recent = insertKnowledge(db, { scope: "--p--", text: "recently liked", importance: 1, now: NOW - 40 * DAY });
  recordKnowledgeLike(db, { knowledgeId: liked.id, source: "auto", ts: NOW - 90 * DAY });
  recordKnowledgeLike(db, { knowledgeId: recent.id, source: "auto", ts: NOW - 1 * DAY });
  const picked = startupKnowledge(db, { scopes: ["--p--"], limit: 3, now: NOW, halfLifeDays: 30 });
  assert.deepEqual(picked.map((item) => item.id), [recent.id, liked.id, cold.id]);
  assert.ok(picked[0].hotness > picked[1].hotness);
  assert.equal(picked[2].likeCount, 0);
});

test("startupKnowledge is scope and count bounded and cold-start orders by importance/recency", (t) => {
  const db = makeStore(t);
  const old = insertKnowledge(db, { scope: "--p--", text: "old", importance: 1, now: NOW - 10 * DAY });
  const important = insertKnowledge(db, { scope: "--p--", text: "important", importance: 3, now: NOW - 20 * DAY });
  const newer = insertKnowledge(db, { scope: "--p--", text: "newer", importance: 2, now: NOW - 1 * DAY });
  insertKnowledge(db, { scope: "--q--", text: "other workspace", importance: 3, now: NOW });
  const all = startupKnowledge(db, { scopes: ["--p--"], limit: 10, now: NOW });
  assert.deepEqual(all.map((item) => item.id), [important.id, newer.id, old.id]);
  assert.deepEqual(startupKnowledge(db, { scopes: ["--p--"], limit: 0, now: NOW }), []);
  assert.deepEqual(startupKnowledge(db, { scopes: [], limit: 5, now: NOW }), []);
});
