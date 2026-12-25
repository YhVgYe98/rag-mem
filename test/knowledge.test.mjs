import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { openStore, setMeta } from "../lib/store.mjs";
import {
  cleanKnowledgeContext,
  cleanKnowledgeText,
  decodeKnowledgeVector,
  deleteKnowledge,
  encodeKnowledgeVector,
  findKnowledgeByHash,
  fitKnowledgeContext,
  formatKnowledgeDate,
  getKnowledge,
  insertKnowledge,
  knowledgeCharCount,
  knowledgeEmbeddingText,
  knowledgeHash,
  knowledgeRerankText,
  knowledgeStats,
  listKnowledge,
  listKnowledgeAudit,
  normalizeKnowledgeText,
  recordKnowledgeAudit,
  rerankKnowledge,
  searchKnowledge,
  updateKnowledge,
} from "../lib/knowledge.mjs";

function makeStore(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-knowledge-"));
  const db = openStore(path.join(dir, "memory.db"));
  t.after(() => {
    db.close();
    fs.rmSync(dir, { recursive: true, force: true });
  });
  return db;
}

function vec(values) {
  const out = new Float32Array(values.length);
  for (let i = 0; i < values.length; i += 1) out[i] = values[i];
  return out;
}

test("context is normalized, bounded, and optional", () => {
  assert.equal(cleanKnowledgeContext("  only   applies\nhere  "), "only applies here");
  assert.equal(cleanKnowledgeContext(""), "");
  const long = cleanKnowledgeContext("长".repeat(200));
  assert.equal(Array.from(long).length, 200);
  assert.equal(Array.from(fitKnowledgeContext("正文", "长".repeat(200), 80)).length, 78);
  assert.equal(fitKnowledgeContext("长".repeat(80), "上下文", 80), "");
  assert.equal(formatKnowledgeDate(Date.UTC(2026, 10, 19, 12)), "2026-11-19");
});

test("embedding text includes context when present", () => {
  assert.equal(knowledgeEmbeddingText({ text: "用 DDR 模式", context: null }), "用 DDR 模式");
  assert.equal(knowledgeEmbeddingText({ text: "用 DDR 模式", context: "仅 PLD" }), "用 DDR 模式\ncontext: 仅 PLD");
  assert.equal(knowledgeEmbeddingText({ text: "", context: "" }), "");
});

test("character counting ignores whitespace and handles surrogate pairs", () => {
  assert.equal(knowledgeCharCount(" 你好 世界 "), 4);
  assert.equal(knowledgeCharCount("用 pnpm"), 5);
  assert.equal(knowledgeCharCount("🙂🙂"), 2);
  assert.equal(knowledgeCharCount(null), 0);
});

test("cleanKnowledgeText strips list markers, fences of quotes and newlines", () => {
  assert.equal(cleanKnowledgeText("- 用 pnpm 安装"), "用 pnpm 安装");
  assert.equal(cleanKnowledgeText("1. dsh-memory 用 SQLite"), "dsh-memory 用 SQLite");
  assert.equal(cleanKnowledgeText("“项目在 /home/yang”"), "项目在 /home/yang");
  assert.equal(cleanKnowledgeText("foo\n\nbar"), "foo bar");
  assert.equal(normalizeKnowledgeText("  a   b "), "a b");
});

test("knowledgeHash ignores scope, case and whitespace", () => {
  assert.equal(knowledgeHash("--p--", "  Use  PNPM "), knowledgeHash("--p--", "use pnpm"));
  assert.equal(knowledgeHash("--p--", "use pnpm"), knowledgeHash("--q--", "use pnpm"));
});

test("insertKnowledge dedupes exact normalized text globally", (t) => {
  const db = makeStore(t);
  const first = insertKnowledge(db, { scope: "--p--", text: "用 pnpm 安装依赖", type: "fact", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  assert.equal(first.inserted, true);
  const second = insertKnowledge(db, { scope: "--p--", text: "  用 pnpm 安装依赖 ", type: "fact" });
  assert.equal(second.inserted, false);
  assert.equal(second.existing.id, first.id);
  const otherScope = insertKnowledge(db, { scope: "--q--", text: "用 pnpm 安装依赖", type: "fact" });
  assert.equal(otherScope.inserted, false);
  assert.equal(otherScope.existing.id, first.id);
  assert.equal(listKnowledge(db).length, 1);
  assert.ok(findKnowledgeByHash(db, knowledgeHash("--p--", "用 pnpm 安装依赖")));
});

test("insertKnowledge stores context and updateKnowledge preserves it unless replaced", (t) => {
  const db = makeStore(t);
  const { id } = insertKnowledge(db, { scope: "--p--", text: "用 DDR 模式运行 bmtest", type: "procedure", context: "  mars5 PLD 验证包  " });
  let row = getKnowledge(db, id);
  assert.equal(row.context, "mars5 PLD 验证包");
  updateKnowledge(db, id, { text: "用 DDR 模式运行 bmtest", importance: 3 });
  row = getKnowledge(db, id);
  assert.equal(row.context, "mars5 PLD 验证包");
  // Context is part of the embedded text, so changing it requires a vector;
  // the metadata-only update above is the path that may omit one.
  updateKnowledge(db, id, { text: "用 DDR 模式运行 bmtest", context: "仅适用于 ASIC 板", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  assert.equal(getKnowledge(db, id).context, "仅适用于 ASIC 板");
  updateKnowledge(db, id, { text: "用 DDR 模式运行 bmtest", context: "", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  assert.equal(getKnowledge(db, id).context, null);
});

test("updateKnowledge refuses a text or context change without a fresh vector", (t) => {
  const db = makeStore(t);
  const { id } = insertKnowledge(db, { scope: "--p--", text: "旧事实", type: "fact", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const textOnly = updateKnowledge(db, id, { text: "新事实" });
  assert.equal(textOnly.updated, false);
  assert.equal(textOnly.missingEmbedding, true);
  assert.equal(getKnowledge(db, id).text, "旧事实");

  const contextOnly = updateKnowledge(db, id, { text: "旧事实", context: "仅限板卡 A" });
  assert.equal(contextOnly.updated, false);
  assert.equal(contextOnly.missingEmbedding, true);
  assert.equal(getKnowledge(db, id).context, null);

  const emptyVector = updateKnowledge(db, id, { text: "新事实", embedding: [] });
  assert.equal(emptyVector.updated, false);
  assert.equal(emptyVector.missingEmbedding, true);
  assert.equal(getKnowledge(db, id).text, "旧事实");

  // Metadata-only updates must not relabel the old vector with a new model
  // version without re-embedding.
  const relabel = updateKnowledge(db, id, { text: "旧事实", embedVer: "v2" });
  assert.equal(relabel.updated, true);
  assert.equal(getKnowledge(db, id).embedVer, "v1");

  const withVector = updateKnowledge(db, id, { text: "新事实", context: "仅限板卡 A", embedding: vec([0, 1, 0, 0]), embedVer: "v1" });
  assert.equal(withVector.updated, true);
  assert.equal(getKnowledge(db, id).text, "新事实");
});

test("insertKnowledge fits context into the one overall character budget", (t) => {
  const db = makeStore(t);
  const { id } = insertKnowledge(db, { scope: "--p--", text: "正".repeat(150), type: "fact", context: "适".repeat(50), maxChars: 160 });
  const row = getKnowledge(db, id);
  assert.equal(knowledgeCharCount(row.text) + knowledgeCharCount(row.context), 160);
});

test("updateKnowledge rewrites text and refuses hash collisions", (t) => {
  const db = makeStore(t);
  const a = insertKnowledge(db, { scope: "--p--", text: "用 npm", type: "fact", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const b = insertKnowledge(db, { scope: "--p--", text: "用 pnpm", type: "fact", embedding: vec([0, 1, 0, 0]), embedVer: "v1" });
  const conflict = updateKnowledge(db, a.id, { text: "用 PNPM" });
  assert.equal(conflict.updated, false);
  assert.equal(conflict.conflict, b.id);
  const updated = updateKnowledge(db, a.id, { text: "改用 pnpm 安装依赖", embedding: vec([0, 0, 1, 0]), embedVer: "v1" });
  assert.equal(updated.updated, true);
  assert.equal(getKnowledge(db, a.id).text, "改用 pnpm 安装依赖");
  assert.equal(getKnowledge(db, b.id).text, "用 pnpm");
  // The new vector replaced the old one; the old query direction no longer hits
  // the rewritten atom.
  const newHit = searchKnowledge(db, { queryVec: vec([0, 0, 1, 0]), embedVer: "v1", k: 5 });
  assert.equal(newHit[0].id, a.id);
  const oldDir = searchKnowledge(db, { queryVec: vec([1, 0, 0, 0]), embedVer: "v1", k: 5 });
  // Top-k has no score floor, so the rewritten atom may still be returned at
  // the tail with a zero dot product; the point is that its old direction score
  // is gone, not that it is absent from the list.
  assert.equal(oldDir.find((row) => row.id === a.id)?.score, 0);
});

test("deleteKnowledge hard-deletes and returns the old text", (t) => {
  const db = makeStore(t);
  const row = insertKnowledge(db, { scope: "--p--", text: "临时事实", type: "fact" });
  const deleted = deleteKnowledge(db, row.id);
  assert.equal(deleted.deleted, true);
  assert.equal(deleted.oldText, "临时事实");
  assert.equal(getKnowledge(db, row.id), null);
  assert.equal(listKnowledge(db).length, 0);
});

test("searchKnowledge ranks by cosine and filters scope/version/dimension", (t) => {
  const db = makeStore(t);
  const a = insertKnowledge(db, { scope: "--p--", text: "A 事实", type: "fact", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const b = insertKnowledge(db, { scope: "--p--", text: "B 事实", type: "fact", embedding: vec([0, 1, 0, 0]), embedVer: "v1" });
  insertKnowledge(db, { scope: "--q--", text: "Q 事实", type: "fact", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const global = insertKnowledge(db, { scope: "global", text: "全局事实", type: "fact", embedding: vec([0, 1, 0, 0]), embedVer: "v1" });
  insertKnowledge(db, { scope: "--p--", text: "旧模型事实", type: "fact", embedding: vec([1, 0, 0, 0]), embedVer: "v0" });
  insertKnowledge(db, { scope: "--p--", text: "维度不符", type: "fact", embedding: vec([1, 0, 0]), embedVer: "v1" });
  const hits = searchKnowledge(db, { queryVec: vec([0.9, 0.1, 0, 0]), scope: "--p--", embedVer: "v1", k: 5 });
  assert.deepEqual(hits.map((hit) => hit.id), [a.id, b.id]);
  assert.ok(hits[0].score > hits[1].score);
  assert.equal(hits[0].score > 0.85, true);
  const withGlobal = searchKnowledge(db, { queryVec: vec([1, 0, 0, 0]), scopes: ["--p--", "global"], embedVer: "v1", k: 5 });
  assert.deepEqual(withGlobal.map((hit) => hit.id), [a.id, b.id, global.id]);
});

test("searchKnowledge fails closed on an explicitly empty scope list", (t) => {
  const db = makeStore(t);
  const workspace = insertKnowledge(db, { scope: "--p--", text: "工作区事实", type: "fact", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  insertKnowledge(db, { scope: "--q--", text: "别的工作区事实", type: "fact", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  insertKnowledge(db, { scope: "global", text: "全局事实", type: "fact", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  // An explicit empty list means "no scope is allowed". Treating it as "no
  // filter" would leak another workspace's atoms into this one.
  assert.deepEqual(searchKnowledge(db, { queryVec: vec([1, 0, 0, 0]), scopes: [], embedVer: "v1", k: 5 }), []);
  assert.deepEqual(searchKnowledge(db, { queryVec: vec([1, 0, 0, 0]), scopes: ["", ""], embedVer: "v1", k: 5 }), []);
  // One workspace scope returns that scope only, global atoms stay out.
  const only = searchKnowledge(db, { queryVec: vec([1, 0, 0, 0]), scopes: ["--p--"], embedVer: "v1", k: 5 });
  assert.deepEqual(only.map((hit) => hit.id), [workspace.id]);
});

test("searchKnowledge only accepts non-empty string scopes and fails closed otherwise", (t) => {
  const db = makeStore(t);
  const workspace = insertKnowledge(db, { scope: "--p--", text: "工作区事实", type: "fact", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  // An atom may carry any scope string, so a non-string entry coerced through
  // String() ("null" / "123") becomes a real, queryable scope instead of
  // failing closed. Store those scopes so the coercion is observable.
  insertKnowledge(db, { scope: "null", text: "名为 null 的 scope", type: "fact", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  insertKnowledge(db, { scope: "123", text: "数字 scope", type: "fact", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  assert.deepEqual(searchKnowledge(db, { queryVec: vec([1, 0, 0, 0]), scopes: [null], embedVer: "v1", k: 5 }), []);
  assert.deepEqual(searchKnowledge(db, { queryVec: vec([1, 0, 0, 0]), scopes: [123], embedVer: "v1", k: 5 }), []);
  assert.deepEqual(searchKnowledge(db, { queryVec: vec([1, 0, 0, 0]), scopes: [null, undefined, ""], embedVer: "v1", k: 5 }), []);
  // A valid entry next to invalid ones survives; only the invalid items are dropped.
  const only = searchKnowledge(db, { queryVec: vec([1, 0, 0, 0]), scopes: ["--p--", null], embedVer: "v1", k: 5 });
  assert.deepEqual(only.map((hit) => hit.id), [workspace.id]);
});

test("searchKnowledge falls back to the indexed embed_ver and fails closed without one", (t) => {
  const db = makeStore(t);
  const current = insertKnowledge(db, { scope: "--p--", text: "当前模型事实", type: "fact", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  insertKnowledge(db, { scope: "--p--", text: "旧模型事实", type: "fact", embedding: vec([1, 0, 0, 0]), embedVer: "v0" });
  // No meta.embed_ver yet: a stale embedding must not be ranked as if current.
  assert.deepEqual(searchKnowledge(db, { queryVec: vec([1, 0, 0, 0]), scope: "--p--", embedVer: null, k: 5 }), []);
  setMeta(db, "embed_ver", "v1");
  const hits = searchKnowledge(db, { queryVec: vec([1, 0, 0, 0]), scope: "--p--", embedVer: null, k: 5 });
  assert.deepEqual(hits.map((hit) => hit.id), [current.id]);
  // Omitting embedVer is the same request as passing null: it reads meta too.
  const omitted = searchKnowledge(db, { queryVec: vec([1, 0, 0, 0]), scope: "--p--", k: 5 });
  assert.deepEqual(omitted.map((hit) => hit.id), [current.id]);
});

test("audit rows are appended and listed newest first", (t) => {
  const db = makeStore(t);
  recordKnowledgeAudit(db, { knowledgeId: "k_x", op: "add", newText: "hello", ts: 1 });
  recordKnowledgeAudit(db, { knowledgeId: "k_x", op: "delete", oldText: "hello", reason: "wrong", ts: 2 });
  const rows = listKnowledgeAudit(db);
  assert.equal(rows.length, 2);
  assert.equal(rows[0].op, "delete");
  assert.equal(rows[0].oldText, "hello");
  assert.equal(knowledgeStats(db).audited, 2);
});

test("vector blobs round-trip through encode/decode", () => {
  const original = vec([0.5, -0.25, 1, 0]);
  const decoded = decodeKnowledgeVector(encodeKnowledgeVector(original));
  assert.deepEqual([...decoded], [...original]);
  assert.equal(decodeKnowledgeVector(null), null);
  assert.equal(decodeKnowledgeVector(new Uint8Array([1, 2, 3])), null);
});

test("knowledgeRerankText combines type, context and text", () => {
  assert.equal(
    knowledgeRerankText({ type: "decision", context: "cv190x", text: "启用 BOOT0" }),
    "decision | context: cv190x | 启用 BOOT0",
  );
  assert.equal(knowledgeRerankText({ type: "fact", text: "plain" }), "fact | plain");
});

test("rerankKnowledge keeps cosine order when reranking is disabled", async () => {
  let called = false;
  const items = [
    { id: "a", text: "alpha", score: 0.9 },
    { id: "b", text: "beta", score: 0.8 },
  ];
  const result = await rerankKnowledge({
    query: "q",
    items,
    limit: 1,
    enabled: false,
    rerank: () => {
      called = true;
      return [0, 1];
    },
  });

  assert.deepEqual(result.map((item) => item.id), ["a"]);
  assert.equal(called, false);
});

test("rerankKnowledge orders by rerank score and cosine tie-break", async () => {
  const items = [
    { id: "a", text: "alpha", score: 0.9 },
    { id: "b", text: "beta", score: 0.8 },
    { id: "c", text: "gamma", score: 0.7 },
  ];
  const result = await rerankKnowledge({
    query: "q",
    items,
    limit: 2,
    enabled: true,
    rerank: async () => [0.1, 0.9, 0.9],
  });

  assert.deepEqual(result.map((item) => item.id), ["b", "c"]);
  assert.equal(result[0].rerankScore, 0.9);
  assert.equal(result[0].score, 0.8);
});

test("rerankKnowledge falls back to cosine order when reranking fails", async () => {
  const warnings = [];
  const items = [
    { id: "a", text: "alpha", score: 0.9 },
    { id: "b", text: "beta", score: 0.8 },
    { id: "c", text: "gamma", score: 0.7 },
  ];
  const result = await rerankKnowledge({
    query: "q",
    items,
    limit: 2,
    enabled: true,
    rerank: async () => {
      throw new Error("boom");
    },
    logger: { warn: (message) => warnings.push(message) },
  });

  assert.deepEqual(result.map((item) => item.id), ["a", "b"]);
  assert.match(warnings[0], /memory knowledge rerank skipped: boom/);
});

test("knowledgeStats groups by type and scope", (t) => {
  const db = makeStore(t);
  insertKnowledge(db, { scope: "--p--", text: "决策一", type: "decision" });
  insertKnowledge(db, { scope: "--p--", text: "事实一", type: "fact" });
  insertKnowledge(db, { scope: "--q--", text: "事实二", type: "fact" });
  const stats = knowledgeStats(db);
  assert.equal(stats.total, 3);
  assert.equal(stats.byType.find((row) => row.type === "fact").n, 2);
  assert.equal(stats.byScope.find((row) => row.scope === "--p--").n, 2);
});
