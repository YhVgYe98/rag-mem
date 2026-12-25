import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { openStore, putTurn, setDistillCursor } from "../lib/store.mjs";
import { decodeKnowledgeVector, getKnowledge, insertKnowledge, knowledgeCharCount, listKnowledge, listKnowledgeAudit } from "../lib/knowledge.mjs";
import {
  DEFAULT_DISTILL_CONFIG,
  DistillEngine,
  buildDecisionPrompt,
  buildExtractionPrompt,
  buildKnowledgeOps,
  buildWindow,
  buildWindowText,
  decideSystemPrompt,
  distillCursorTarget,
  extractSystemPrompt,
  mergeSourceTurns,
  parseDecisionsResponse,
  parseFactsResponse,
  parseJsonObject,
  planDistillRun,
  resolveRouteFromLog,
} from "../lib/distill.mjs";

function makeStore(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-distill-"));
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

const TURN = {
  id: 1,
  seq: 1,
  project: "--p--",
  ts: 1000,
  user_text: "请帮我实现知识蒸馏功能，要求每条知识不超过一百字，并且避免重复条目。",
  asst_text: "好的，我先检查现有插件的存储层，再加入知识表、抽取调用、判重调用和审计记录。",
};

const CONFIG = { maxChars: 100, maxFacts: 3, neighbors: 5, retries: 2, embedVer: "v1", model: "test-model", minWindowChars: 5 };

function fakeLlm(script) {
  const calls = [];
  return {
    calls,
    async call(request) {
      calls.push(request);
      const queue = script[request.kind] ?? [];
      const next = queue.shift();
      if (next === undefined) throw new Error("unexpected " + request.kind + " call");
      if (typeof next === "function") return next(request);
      return { text: next };
    },
  };
}

function embedFor(map, fallback = vec([1, 0, 0, 0])) {
  return async (texts) => texts.map((text) => map[text] ?? fallback);
}

function engineFor(db, llm, embed, config = {}, logger = null) {
  return new DistillEngine({ db, config: { ...CONFIG, ...config }, callLlm: llm.call, embed, logger });
}

function loggerFor(warns) {
  return { warn: (message) => warns.push(message) };
}

test("parseJsonObject tolerates fences and surrounding prose", () => {
  assert.deepEqual(parseJsonObject("{\"a\":1}"), { a: 1 });
  assert.deepEqual(parseJsonObject("前言\n" + String.fromCharCode(96).repeat(3) + "json\n{\"a\":2}\n" + String.fromCharCode(96).repeat(3) + "\n后记"), { a: 2 });
  assert.deepEqual(parseJsonObject("说明 {\"facts\":[]} 结束"), { facts: [] });
  assert.equal(parseJsonObject("no json here"), null);
});

test("buildWindow renders oldest-first and drops the newest turn over budget", () => {
  const turns = [
    { id: 1, seq: 1, user_text: "u1", asst_text: "a1" },
    { id: 2, seq: 2, user_text: "u2", asst_text: "a2" },
    { id: 3, seq: 3, user_text: "u3", asst_text: "a3" },
  ];
  const full = buildWindow(turns, { maxCharsPerTurn: 100, maxTotalChars: 1000 });
  assert.equal(full.text, "用户: u1\n助手: a1\n\n用户: u2\n助手: a2\n\n用户: u3\n助手: a3");
  assert.deepEqual(full.includedTurns.map((turn) => turn.seq), [1, 2, 3]);
  assert.equal(full.coveredSeq, 3);
  // The window is the *oldest* undistilled turns: a tight budget drops newer
  // evidence instead of the older turns the cursor has to move past.
  const capped = buildWindow(turns, { maxCharsPerTurn: 100, maxTotalChars: 20 });
  assert.match(capped.text, /u1/);
  assert.doesNotMatch(capped.text, /u3/);
  assert.deepEqual(capped.includedTurns.map((turn) => turn.seq), [1]);
  assert.equal(capped.coveredSeq, 1);
  // buildWindowText stays a thin text-only wrapper for existing callers.
  assert.equal(buildWindowText(turns, { maxCharsPerTurn: 100, maxTotalChars: 20 }), capped.text);
  const truncated = buildWindow([{ id: 1, seq: 1, user_text: "x".repeat(30), asst_text: "" }], { maxCharsPerTurn: 10, maxTotalChars: 1000 });
  assert.equal(truncated.text, "用户: xxxxxx…");
});

test("buildWindow covers empty turns without spending budget", () => {
  const turns = [
    { id: 1, seq: 1, user_text: "", asst_text: "" },
    { id: 2, seq: 2, user_text: "u2", asst_text: "a2" },
    { id: 3, seq: 3, user_text: "  ", asst_text: "\n" },
  ];
  const window = buildWindow(turns, { maxCharsPerTurn: 100, maxTotalChars: 1000 });
  assert.equal(window.text, "用户: u2\n助手: a2");
  assert.deepEqual(window.includedTurns.map((turn) => turn.seq), [2]);
  // Nothing to distill, but the cursor must still move past these rows.
  assert.equal(window.coveredSeq, 3);
});

test("buildWindow keeps the first non-empty turn even when it exceeds the total budget", () => {
  const window = buildWindow([{ id: 1, seq: 4, user_text: "u".repeat(50), asst_text: "" }], { maxCharsPerTurn: 100, maxTotalChars: 5 });
  assert.match(window.text, /u{50}/);
  assert.deepEqual(window.includedTurns.map((turn) => turn.seq), [4]);
  assert.equal(window.coveredSeq, 4);
});

test("the default window keeps full five-turn text without a character budget", () => {
  assert.equal(DEFAULT_DISTILL_CONFIG.windowMaxCharsPerTurn, 0);
  assert.equal(DEFAULT_DISTILL_CONFIG.windowMaxTotalChars, 0);
  const turns = [1, 2, 3, 4, 5].map((seq) => ({ id: seq, seq, user_text: "用".repeat(2000), asst_text: "" }));
  const window = buildWindow(turns, {
    maxCharsPerTurn: DEFAULT_DISTILL_CONFIG.windowMaxCharsPerTurn,
    maxTotalChars: DEFAULT_DISTILL_CONFIG.windowMaxTotalChars,
  });
  assert.equal(window.includedTurns.length, 5);
  assert.equal(window.coveredSeq, 5);
  // Both old caps would have truncated this window: 2000 chars per turn and
  // 10,028 chars total. Full text must keep all five turns intact.
  assert.equal(window.text.includes("…"), false);
  assert.match(window.text, /用{2000}/);
  assert.ok(Array.from(window.text).length > 8000);
});

test("extraction prompt carries limits and feedback; decision prompt carries neighbour ids", () => {
  const extract = buildExtractionPrompt({ windowText: "对话", maxChars: 100, maxFacts: 3, feedback: "超长" });
  assert.match(extract, /最多 3 条/);
  assert.match(extract, /超长/);
  assert.match(extractSystemPrompt({ maxChars: 100, maxFacts: 3 }), /100/);
  const decision = buildDecisionPrompt({
    candidates: [{ index: 0, text: "候选", type: "fact", neighbors: [{ id: "k_1", text: "旧", type: "fact", createdAt: 1 }] }],
    maxChars: 100,
  });
  assert.match(decision, /k_1/);
  assert.match(decision, /候选/);
  assert.match(decideSystemPrompt({ maxChars: 100 }), /NOOP/);
});

test("parseFactsResponse validates lengths and normalizes types", () => {
  const longText = "长".repeat(101);
  const payload = {
    facts: [
      { text: "  用 pnpm 安装依赖 ", type: "PROCEDURE", importance: 9 },
      { text: longText, type: "fact" },
      { text: "", type: "fact" },
      { text: "x", type: "fact" },
    ],
  };
  const parsed = parseFactsResponse(JSON.stringify(payload), { maxChars: 100, maxFacts: 5 });
  assert.equal(parsed.error, null);
  assert.equal(parsed.facts.length, 1);
  assert.deepEqual(parsed.facts[0], { text: "用 pnpm 安装依赖", type: "procedure", importance: 3, chars: 9, context: null });
  const reasons = parsed.rejected.map((item) => item.reason).sort();
  assert.deepEqual(reasons, ["empty", "too_long", "too_short"]);
  const spaced = "a".repeat(80) + " " + "b".repeat(80);
  assert.equal(knowledgeCharCount(spaced), 160);
  const overflow = parseFactsResponse(JSON.stringify({ facts: [{ text: spaced, type: "fact" }] }), { maxChars: 160, maxFacts: 1 });
  assert.equal(overflow.facts.length, 0);
  assert.equal(overflow.rejected[0].reason, "too_long");
  assert.equal(overflow.rejected[0].chars, 161);
  assert.deepEqual(mergeSourceTurns([1, 2], [2, 3]), [1, 2, 3]);
  assert.equal(mergeSourceTurns([], Array.from({ length: 25 }, (_, i) => i + 1)).length, 25);
  assert.equal(parseFactsResponse("not json", { maxChars: 100, maxFacts: 3 }).error, "无法解析 JSON");
  assert.match(parseFactsResponse(JSON.stringify({ wrong: [] }), { maxChars: 100, maxFacts: 3 }).error, /facts/);
});

test("parseFactsResponse keeps an optional normalized context", () => {
  const parsed = parseFactsResponse(JSON.stringify({
    facts: [{ text: "bmtest 用 DDR 模式", type: "fact", context: "仅适用于 mars5 PLD 验证包" }],
  }), { maxChars: 100, maxFacts: 3 });
  assert.equal(parsed.facts.length, 1);
  assert.equal(parsed.facts[0].context, "仅适用于 mars5 PLD 验证包");
  assert.equal(parseFactsResponse(JSON.stringify({ facts: [{ text: "无上下文事实", type: "fact" }] }), { maxChars: 100, maxFacts: 3 }).facts[0].context, null);
  const fitted = parseFactsResponse(JSON.stringify({ facts: [{ text: "正".repeat(150), type: "fact", context: "适".repeat(50) }] }), { maxChars: 160, maxFacts: 3 }).facts[0];
  assert.equal(knowledgeCharCount(fitted.text) + knowledgeCharCount(fitted.context), 160);
});

test("parseDecisionsResponse validates ops, target ids and lengths", () => {
  const candidates = [
    { index: 0, text: "候选一", neighbors: [{ id: "k_a" }, { id: "k_b" }] },
    { index: 1, text: "候选二", neighbors: [{ id: "k_c" }] },
  ];
  const parsed = parseDecisionsResponse(JSON.stringify({
    decisions: [
      { candidate: 0, op: "UPDATE", target_id: "k_a", text: "改写后" },
      { candidate: 1, op: "DELETE", target_id: "k_c", reason: "错误" },
    ],
  }), { candidates, maxChars: 100 });
  assert.equal(parsed.errors.length, 0);
  assert.deepEqual(parsed.decisions.get(0), { op: "UPDATE", targetId: "k_a", text: "改写后" });
  assert.deepEqual(parsed.decisions.get(1), { op: "DELETE", targetId: "k_c", reason: "错误" });

  const invalid = parseDecisionsResponse(JSON.stringify({
    decisions: [
      { candidate: 0, op: "MERGE" },
      { candidate: 0, op: "ADD", text: "重复候选" },
      { candidate: 1, op: "DELETE", target_id: "k_unknown" },
      { candidate: 9, op: "NOOP" },
      { candidate: 1, op: "ADD", text: "长".repeat(101) },
    ],
  }), { candidates, maxChars: 100 });
  assert.equal(invalid.decisions.size, 0);
  assert.equal(invalid.errors.length, 5);
});

test("parseDecisionsResponse keeps only the first candidate decision per target", () => {
  const candidates = [
    { index: 0, text: "候选一", neighbors: [{ id: "k_a" }] },
    { index: 1, text: "候选二", neighbors: [{ id: "k_a" }] },
  ];
  // JSON order must not pick the winner: the lowest candidate index owns the
  // target, so the outcome stays deterministic whatever order the model emits.
  const parsed = parseDecisionsResponse(JSON.stringify({
    decisions: [
      { candidate: 1, op: "UPDATE", target_id: "k_a", text: "候选二改写" },
      { candidate: 0, op: "UPDATE", target_id: "k_a", text: "候选一改写" },
    ],
  }), { candidates, maxChars: 100 });
  assert.equal(parsed.decisions.size, 1);
  assert.equal(parsed.decisions.get(0).text, "候选一改写");
  assert.equal(parsed.errors.length, 1);
  assert.match(parsed.errors[0], /candidate 1/);
  assert.match(parsed.errors[0], /k_a/);
});

test("resolveRouteFromLog uses the newest request header", () => {
  const log = [
    { type: "request/header", data: { header: { config: { provider: "p1", model: "m1" } } } },
    { type: "user/message", data: {} },
    { type: "request/header", data: { header: { config: { provider: "p2", model: "m2", reasoningEffort: "high" } } } },
  ];
  assert.deepEqual(resolveRouteFromLog(log), { provider: "p2", model: "m2", reasoningEffort: "high" });
  assert.equal(resolveRouteFromLog([{ type: "user/message" }]), null);
});

test("engine adds atoms with one call when no neighbour exists", async (t) => {
  const db = makeStore(t);
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "用 pnpm 安装依赖", type: "procedure" }, { text: "dsh-memory 用 SQLite 存储", type: "fact" }] })],
  });
  const embed = embedFor({ "用 pnpm 安装依赖": vec([1, 0, 0, 0]), "dsh-memory 用 SQLite 存储": vec([0, 1, 0, 0]) });
  const result = await engineFor(db, llm, embed).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.added, 2);
  assert.equal(result.updated, 0);
  assert.equal(llm.calls.filter((call) => call.kind === "extract").length, 1);
  assert.equal(llm.calls.filter((call) => call.kind === "decide").length, 0);
  assert.equal(listKnowledge(db, { scope: "--p--" }).length, 2);
  assert.deepEqual(listKnowledgeAudit(db).map((row) => row.op), ["add", "add"]);
});

test("engine stores the optional context on ADD", async (t) => {
  const db = makeStore(t);
  const llm = fakeLlm({ extract: [JSON.stringify({ facts: [{ text: "bmtest 需要 DDR 模式", type: "procedure", context: "仅适用于 PLD 验证包" }] })] });
  const result = await engineFor(db, llm, embedFor({ "bmtest 需要 DDR 模式": vec([1, 0, 0, 0]) })).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.added, 1);
  const [row] = listKnowledge(db, { scope: "--p--" });
  assert.equal(row.context, "仅适用于 PLD 验证包");
});

test("ADD decision writes the decision text and context instead of the candidate", async (t) => {
  const db = makeStore(t);
  insertKnowledge(db, { scope: "--p--", text: "用 npm 安装依赖", type: "procedure", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "安装依赖用 npm", type: "procedure" }] })],
    decide: [JSON.stringify({ decisions: [{ candidate: 0, op: "ADD", text: "安装依赖统一用 pnpm", context: "适用于 dsh-memory 仓库" }] })],
  });
  const embedded = [];
  const embed = async (texts) => {
    embedded.push(...texts);
    return texts.map(() => vec([1, 0, 0, 0]));
  };
  const result = await engineFor(db, llm, embed).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.added, 1);
  assert.equal(result.updated, 0);
  const rows = listKnowledge(db, { scope: "--p--" });
  const added = rows.find((item) => item.text === "安装依赖统一用 pnpm");
  assert.ok(added, "the decision text must be the stored text");
  assert.equal(added.context, "适用于 dsh-memory 仓库");
  assert.ok(!rows.some((item) => item.text === "安装依赖用 npm"), "the candidate text must not be stored");
  // The stored vector has to describe the stored text, like the UPDATE branch.
  assert.ok(embedded.includes("安装依赖统一用 pnpm\ncontext: 适用于 dsh-memory 仓库"));
  const audit = listKnowledgeAudit(db).find((item) => item.op === "add");
  assert.equal(audit.newText, "安装依赖统一用 pnpm");
});

test("a failed re-embed falls back to the candidate body so text and vector agree", async (t) => {
  const db = makeStore(t);
  insertKnowledge(db, { scope: "--p--", text: "用 npm 安装依赖", type: "procedure", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "安装依赖用 npm", type: "procedure", context: "仅限旧仓库" }] })],
    decide: [JSON.stringify({ decisions: [{ candidate: 0, op: "ADD", text: "安装依赖统一用 pnpm", context: "适用于 dsh-memory 仓库" }] })],
  });
  // The probe and the candidate batch embed fine; embedding the decided body
  // fails, and the only vector left is the candidate's.
  const embed = async (texts) => {
    if (texts.some((text) => text.includes("安装依赖统一用 pnpm"))) throw new Error("embed down");
    return texts.map(() => vec([1, 0, 0, 0]));
  };
  const warns = [];
  const result = await engineFor(db, llm, embed, {}, loggerFor(warns)).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.added, 1);
  const rows = listKnowledge(db, { scope: "--p--" });
  const added = rows.find((item) => item.text === "安装依赖用 npm");
  assert.ok(added, "an unembeddable decision body must not be stored with the candidate vector");
  assert.equal(added.context, "仅限旧仓库");
  assert.ok(!rows.some((item) => item.text === "安装依赖统一用 pnpm"));
  const stored = db.prepare("SELECT embedding FROM knowledge WHERE id = ?").get(added.id);
  assert.deepEqual(Array.from(decodeKnowledgeVector(stored.embedding)), [1, 0, 0, 0]);
  assert.equal(warns.length, 1);
  assert.match(warns[0], /candidate body/);
  const audit = listKnowledgeAudit(db).find((item) => item.op === "add");
  assert.equal(audit.newText, "安装依赖用 npm");
});

test("ADD decision context is trimmed against the final decision text", async (t) => {
  const db = makeStore(t);
  insertKnowledge(db, { scope: "--p--", text: "用 npm 安装依赖", type: "procedure", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const longText = "甲".repeat(90);
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "安装依赖用 npm", type: "procedure", context: "短上下文" }] })],
    decide: [JSON.stringify({ decisions: [{ candidate: 0, op: "ADD", text: longText, context: "乙".repeat(50) }] })],
  });
  const result = await engineFor(db, llm, embedFor({ "安装依赖用 npm": vec([1, 0, 0, 0]) })).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.added, 1);
  const added = listKnowledge(db, { scope: "--p--" }).find((item) => item.text === longText);
  assert.ok(added, "the decision text must be stored untrimmed");
  // The budget applies to what is finally written: the longer decision text
  // leaves less room for the context, whatever the candidate carried.
  assert.equal(knowledgeCharCount(added.text) + knowledgeCharCount(added.context), 100);
  assert.ok(added.context.endsWith("…"));
});

test("ADD decision without text or context falls back to the candidate body", async (t) => {
  const db = makeStore(t);
  insertKnowledge(db, { scope: "--p--", text: "用 npm 安装依赖", type: "procedure", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "安装依赖用 npm", type: "procedure", context: "仅限旧仓库" }] })],
    decide: [JSON.stringify({ decisions: [{ candidate: 0, op: "ADD" }] })],
  });
  const result = await engineFor(db, llm, embedFor({ "安装依赖用 npm": vec([1, 0, 0, 0]) })).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.added, 1);
  const added = listKnowledge(db, { scope: "--p--" }).find((item) => item.text === "安装依赖用 npm");
  assert.ok(added, "the candidate text must be stored when the decision omits it");
  assert.equal(added.context, "仅限旧仓库");
});

test("exact normalized duplicates become NOOP without a reconciliation call", async (t) => {
  const db = makeStore(t);
  insertKnowledge(db, { scope: "--p--", text: "用 pnpm 安装依赖", type: "procedure", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const llm = fakeLlm({ extract: [JSON.stringify({ facts: [{ text: "  用 pnpm 安装依赖 ", type: "procedure" }] })] });
  const result = await engineFor(db, llm, embedFor({ "用 pnpm 安装依赖": vec([1, 0, 0, 0]) })).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.skipped, undefined);
  assert.equal(result.noop, 1);
  assert.equal(result.added, 0);
  assert.equal(llm.calls.filter((call) => call.kind === "decide").length, 0);
  assert.equal(listKnowledge(db, { scope: "--p--" }).length, 1);
});

test("UPDATE rewrites the target atom and audits old and new text", async (t) => {
  const db = makeStore(t);
  const existing = insertKnowledge(db, { scope: "--p--", text: "用 npm 安装依赖", type: "procedure", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "用 pnpm 安装依赖", type: "procedure" }] })],
    decide: [JSON.stringify({ decisions: [{ candidate: 0, op: "UPDATE", target_id: existing.id, text: "用 pnpm 安装依赖" }] })],
  });
  const embed = embedFor({ "用 npm 安装依赖": vec([1, 0, 0, 0]), "用 pnpm 安装依赖": vec([1, 0, 0, 0]) });
  const result = await engineFor(db, llm, embed).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.updated, 1);
  assert.equal(getKnowledge(db, existing.id).text, "用 pnpm 安装依赖");
  const audit = listKnowledgeAudit(db);
  assert.equal(audit[0].op, "update");
  assert.equal(audit[0].oldText, "用 npm 安装依赖");
  assert.equal(audit[0].newText, "用 pnpm 安装依赖");
});

test("UPDATE can target an imported global atom from a workspace distillation", async (t) => {
  const db = makeStore(t);
  const global = insertKnowledge(db, { scope: "global", text: "用 npm 安装依赖", type: "procedure", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "用 pnpm 安装依赖", type: "procedure" }] })],
    decide: [JSON.stringify({ decisions: [{ candidate: 0, op: "UPDATE", target_id: global.id, text: "用 pnpm 安装依赖" }] })],
  });
  const embed = embedFor({ "用 pnpm 安装依赖": vec([1, 0, 0, 0]), "用 npm 安装依赖": vec([1, 0, 0, 0]) });
  const result = await engineFor(db, llm, embed).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.updated, 1);
  assert.equal(getKnowledge(db, global.id).text, "用 pnpm 安装依赖");
});

test("UPDATE replaces an explicit context and keeps the stored one when omitted", async (t) => {
  const db = makeStore(t);
  const first = insertKnowledge(db, { scope: "--p--", text: "用 npm 安装依赖", context: "旧仓库", type: "procedure", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "安装依赖用 npm", type: "procedure" }] })],
    decide: [JSON.stringify({ decisions: [{ candidate: 0, op: "UPDATE", target_id: first.id, text: "安装依赖用 pnpm", context: "新仓库" }] })],
  });
  const embed = embedFor({ "安装依赖用 npm": vec([1, 0, 0, 0]), "安装依赖用 pnpm\ncontext: 新仓库": vec([1, 0, 0, 0]) });
  const result = await engineFor(db, llm, embed).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.updated, 1);
  assert.equal(getKnowledge(db, first.id).context, "新仓库");

  const db2 = makeStore(t);
  const second = insertKnowledge(db2, { scope: "--p--", text: "用 npm 安装依赖", context: "旧仓库", type: "procedure", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const llm2 = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "安装依赖用 npm", type: "procedure" }] })],
    decide: [JSON.stringify({ decisions: [{ candidate: 0, op: "UPDATE", target_id: second.id, text: "安装依赖用 pnpm" }] })],
  });
  const embed2 = embedFor({ "安装依赖用 npm": vec([1, 0, 0, 0]), "安装依赖用 pnpm\ncontext: 旧仓库": vec([1, 0, 0, 0]) });
  const result2 = await engineFor(db2, llm2, embed2).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result2.updated, 1);
  assert.equal(getKnowledge(db2, second.id).context, "旧仓库");
});

test("DELETE hard-deletes the target atom and audits the old text", async (t) => {
  const db = makeStore(t);
  const existing = insertKnowledge(db, { scope: "--p--", text: "这条记忆是错的", type: "fact", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "这条记忆其实不成立", type: "fact" }] })],
    decide: [JSON.stringify({ decisions: [{ candidate: 0, op: "DELETE", target_id: existing.id, reason: "内容错误" }] })],
  });
  const embed = embedFor({ "这条记忆其实不成立": vec([1, 0, 0, 0]), "这条记忆是错的": vec([1, 0, 0, 0]) });
  const result = await engineFor(db, llm, embed).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.deleted, 1);
  assert.equal(getKnowledge(db, existing.id), null);
  assert.equal(listKnowledge(db, { scope: "--p--" }).length, 0);
  const audit = listKnowledgeAudit(db);
  assert.equal(audit[0].op, "delete");
  assert.equal(audit[0].oldText, "这条记忆是错的");
});

test("NOOP leaves the atom untouched", async (t) => {
  const db = makeStore(t);
  const existing = insertKnowledge(db, { scope: "--p--", text: "用 pnpm 安装依赖", type: "procedure", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "安装依赖用 pnpm", type: "procedure" }] })],
    decide: [JSON.stringify({ decisions: [{ candidate: 0, op: "NOOP" }] })],
  });
  const embed = embedFor({ "安装依赖用 pnpm": vec([1, 0, 0, 0]), "用 pnpm 安装依赖": vec([1, 0, 0, 0]) });
  const result = await engineFor(db, llm, embed).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.noop, 1);
  assert.equal(getKnowledge(db, existing.id).text, "用 pnpm 安装依赖");
});

test("over-long facts are regenerated with feedback before anything is stored", async (t) => {
  const db = makeStore(t);
  const longText = "长".repeat(120);
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: longText, type: "fact" }] }), JSON.stringify({ facts: [{ text: "精简后的知识", type: "fact" }] })],
  });
  const embed = embedFor({ "精简后的知识": vec([1, 0, 0, 0]) });
  const result = await engineFor(db, llm, embed).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  const extractCalls = llm.calls.filter((call) => call.kind === "extract");
  assert.equal(extractCalls.length, 2);
  assert.match(extractCalls[1].prompt, /超长/);
  assert.equal(result.added, 1);
  assert.equal(listKnowledge(db, { scope: "--p--" })[0].text, "精简后的知识");
});

test("unparseable extraction is retried and finally yields no facts", async (t) => {
  const db = makeStore(t);
  const llm = fakeLlm({ extract: ["not json", "still not json", "again not json"] });
  const result = await engineFor(db, llm, embedFor({})).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.skipped, "no-facts");
  assert.equal(llm.calls.filter((call) => call.kind === "extract").length, 3);
  assert.equal(listKnowledge(db).length, 0);
});

test("invalid reconciliation output is retried, then applied", async (t) => {
  const db = makeStore(t);
  const existing = insertKnowledge(db, { scope: "--p--", text: "用 npm 安装依赖", type: "procedure", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "用 pnpm 安装依赖", type: "procedure" }] })],
    decide: [
      JSON.stringify({ decisions: [{ candidate: 0, op: "MERGE" }] }),
      JSON.stringify({ decisions: [{ candidate: 0, op: "UPDATE", target_id: existing.id, text: "用 pnpm 安装依赖" }] }),
    ],
  });
  const embed = embedFor({ "用 pnpm 安装依赖": vec([1, 0, 0, 0]), "用 npm 安装依赖": vec([1, 0, 0, 0]) });
  const result = await engineFor(db, llm, embed).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.updated, 1);
  assert.equal(llm.calls.filter((call) => call.kind === "decide").length, 2);
  assert.match(llm.calls.filter((call) => call.kind === "decide")[1].prompt, /不合格/);
});

test("embedder failure skips before spending an extraction call", async (t) => {
  const db = makeStore(t);
  const llm = fakeLlm({ extract: [JSON.stringify({ facts: [] })] });
  const embed = async () => {
    throw new Error("no models");
  };
  const result = await engineFor(db, llm, embed).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.skipped, "embedder-unavailable");
  assert.equal(llm.calls.length, 0);
  assert.equal(result.coveredSeq, undefined);
});

test("engine stores only the turns that entered the prompt and reports their covered seq", async (t) => {
  const db = makeStore(t);
  const turns = [
    { id: 11, seq: 1, project: "--p--", ts: 1, user_text: "u1", asst_text: "a1" },
    { id: 12, seq: 2, project: "--p--", ts: 2, user_text: "u2", asst_text: "a2" },
  ];
  const llm = fakeLlm({ extract: [JSON.stringify({ facts: [{ text: "窗口知识", type: "fact" }] })] });
  const embed = embedFor({ "窗口知识": vec([1, 0, 0, 0]) });
  const result = await engineFor(db, llm, embed, { windowMaxCharsPerTurn: 100, windowMaxTotalChars: 20 }).run({ sessionId: "s1", scope: "--p--", turns });
  assert.equal(result.added, 1);
  assert.equal(result.coveredSeq, 1);
  assert.match(llm.calls[0].prompt, /u1/);
  assert.doesNotMatch(llm.calls[0].prompt, /u2/);
  const [row] = listKnowledge(db, { scope: "--p--" });
  assert.deepEqual(row.sourceTurns, [11], "source_turns must be the evidence that reached the prompt");
});

test("a no-facts run still reports coveredSeq so the cursor can move past the window", async (t) => {
  const db = makeStore(t);
  const turns = [{ id: 21, seq: 4, project: "--p--", ts: 4, user_text: "u4", asst_text: "a4" }];
  const llm = fakeLlm({ extract: ["not json", "still not json", "again not json"] });
  const result = await engineFor(db, llm, embedFor({})).run({ sessionId: "s1", scope: "--p--", turns });
  assert.equal(result.skipped, "no-facts");
  assert.equal(result.coveredSeq, 4);
});

test("an llm-error run reports no coveredSeq so the same window is retried", async (t) => {
  const db = makeStore(t);
  const turns = [{ id: 31, seq: 5, project: "--p--", ts: 5, user_text: "u5", asst_text: "a5" }];
  const result = await engineFor(db, fakeLlm({}), embedFor({})).run({ sessionId: "s1", scope: "--p--", turns });
  assert.equal(result.skipped, "llm-error");
  assert.equal(result.coveredSeq, undefined);
});

test("a deterministic max-tokens extraction consumes the window instead of stalling", async (t) => {
  const db = makeStore(t);
  const turns = [{ id: 32, seq: 6, project: "--p--", ts: 6, user_text: "u6", asst_text: "a6" }];
  const err = Object.assign(new Error("truncated at maxTokens"), { code: "AUX_MAX_TOKENS" });
  const llm = fakeLlm({ extract: [() => { throw err; }] });
  const result = await engineFor(db, llm, embedFor({})).run({ sessionId: "s1", scope: "--p--", turns });
  assert.equal(result.skipped, "max-tokens");
  assert.equal(llm.calls.length, 1);
  assert.equal(result.coveredSeq, 6);
});

test("a deterministic max-tokens decision also consumes the window", async (t) => {
  const db = makeStore(t);
  const existing = insertKnowledge(db, { scope: "--p--", text: "用 npm 安装依赖", type: "procedure", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const err = Object.assign(new Error("truncated at maxTokens"), { code: "AUX_MAX_TOKENS" });
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "用 pnpm 安装依赖", type: "procedure" }] })],
    decide: [() => { throw err; }],
  });
  const embed = embedFor({ "用 npm 安装依赖": vec([1, 0, 0, 0]), "用 pnpm 安装依赖": vec([1, 0, 0, 0]) });
  const result = await engineFor(db, llm, embed).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.skipped, "max-tokens");
  assert.equal(result.coveredSeq, TURN.seq);
  assert.equal(getKnowledge(db, existing.id).text, "用 npm 安装依赖");
  assert.equal(listKnowledgeAudit(db).length, 0);
});

test("buildKnowledgeOps adds no-neighbour candidates even in a mixed batch", () => {
  const candidates = [
    { index: 0, existing: null, neighbors: [{ id: "k1" }], text: "a" },
    { index: 1, existing: null, neighbors: [], text: "b" },
    { index: 2, existing: { id: "k2" }, neighbors: [], text: "c" },
  ];
  const decisions = new Map([[0, { op: "NOOP" }], [1, { op: "NOOP" }]]);
  const ops = buildKnowledgeOps(candidates, decisions);
  assert.deepEqual(ops.map((op) => op.kind), ["NOOP", "ADD", "NOOP"]);
  assert.equal(ops[1].candidate.index, 1);
});

test("a window of empty turns advances coveredSeq instead of stalling", async (t) => {
  const db = makeStore(t);
  const turns = [{ id: 41, seq: 7, project: "--p--", ts: 7, user_text: " ", asst_text: "\n" }];
  const llm = fakeLlm({});
  const result = await engineFor(db, llm, embedFor({})).run({ sessionId: "s1", scope: "--p--", turns });
  assert.equal(result.skipped, "window-too-small");
  assert.equal(result.coveredSeq, 7);
  assert.equal(llm.calls.length, 0);
});

test("distillCursorTarget advances only consumed windows and successful runs", () => {
  assert.equal(distillCursorTarget({ facts: 1, added: 1, coveredSeq: 3 }), 3);
  assert.equal(distillCursorTarget({ skipped: "no-facts", coveredSeq: 4 }), 4);
  assert.equal(distillCursorTarget({ skipped: "window-too-small", coveredSeq: 5 }), 5);
  assert.equal(distillCursorTarget({ skipped: "max-tokens", coveredSeq: 6 }), 6);
  assert.equal(distillCursorTarget({ skipped: "llm-error", error: "boom" }), null);
  assert.equal(distillCursorTarget({ skipped: "embedder-unavailable", error: "no models" }), null);
  assert.equal(distillCursorTarget({ skipped: "window-too-small" }), null);
  assert.equal(distillCursorTarget(null), null);
});

test("invalid reconciliation after retries falls back to NOOP for candidates with neighbours", async (t) => {
  const db = makeStore(t);
  const existing = insertKnowledge(db, { scope: "--p--", text: "用 npm 安装依赖", type: "procedure", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "用 pnpm 安装依赖", type: "procedure" }] })],
    decide: ["not json", "still not json", "again not json"],
  });
  const embed = embedFor({ "用 pnpm 安装依赖": vec([1, 0, 0, 0]), "用 npm 安装依赖": vec([1, 0, 0, 0]) });
  const result = await engineFor(db, llm, embed).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.noop, 1);
  assert.equal(result.added, 0);
  assert.equal(getKnowledge(db, existing.id).text, "用 npm 安装依赖");
  assert.equal(llm.calls.filter((call) => call.kind === "decide").length, 3);
});

test("two candidates updating the same target apply only the first decision", async (t) => {
  const db = makeStore(t);
  const target = insertKnowledge(db, { scope: "--p--", text: "用 npm 安装依赖", type: "procedure", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "安装依赖用 npm", type: "procedure" }, { text: "安装依赖需要 pnpm", type: "procedure" }] })],
    decide: [JSON.stringify({ decisions: [
      { candidate: 0, op: "UPDATE", target_id: target.id, text: "安装依赖用 pnpm" },
      { candidate: 1, op: "UPDATE", target_id: target.id, text: "安装依赖必须用 pnpm" },
    ] })],
  });
  const embed = embedFor({
    "安装依赖用 npm": vec([1, 0, 0, 0]),
    "安装依赖需要 pnpm": vec([0, 1, 0, 0]),
    "安装依赖用 pnpm": vec([1, 0, 0, 0]),
    "安装依赖必须用 pnpm": vec([1, 0, 0, 0]),
  });
  const result = await engineFor(db, llm, embed, { retries: 0 }).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.updated, 1);
  assert.equal(result.noop, 1);
  assert.equal(result.deleted, 0);
  assert.equal(getKnowledge(db, target.id).text, "安装依赖用 pnpm");
  assert.equal(listKnowledge(db, { scope: "--p--" }).length, 1, "the second decision must not add a row");
  assert.equal(listKnowledgeAudit(db).length, 1, "stats and the audit trail must match the single write");
});

test("a second candidate cannot delete a target already updated in the same pass", async (t) => {
  const db = makeStore(t);
  const target = insertKnowledge(db, { scope: "--p--", text: "用 npm 安装依赖", type: "procedure", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "安装依赖用 npm", type: "procedure" }, { text: "安装依赖需要 pnpm", type: "procedure" }] })],
    decide: [JSON.stringify({ decisions: [
      { candidate: 0, op: "UPDATE", target_id: target.id, text: "安装依赖用 pnpm" },
      { candidate: 1, op: "DELETE", target_id: target.id, reason: "旧结论已过时" },
    ] })],
  });
  const embed = embedFor({
    "安装依赖用 npm": vec([1, 0, 0, 0]),
    "安装依赖需要 pnpm": vec([0, 1, 0, 0]),
    "安装依赖用 pnpm": vec([1, 0, 0, 0]),
  });
  const result = await engineFor(db, llm, embed, { retries: 0 }).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.updated, 1);
  assert.equal(result.deleted, 0);
  assert.equal(result.noop, 1);
  assert.equal(getKnowledge(db, target.id).text, "安装依赖用 pnpm");
  assert.deepEqual(listKnowledgeAudit(db).map((row) => row.op), ["update"]);
});

test("the lowest candidate index owns the target whatever its op", async (t) => {
  const db = makeStore(t);
  const target = insertKnowledge(db, { scope: "--p--", text: "这条记忆是错的", type: "fact", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "这条记忆不成立", type: "fact" }, { text: "这条记忆其实是错的", type: "fact" }] })],
    // The model emits candidate 1 first and candidate 0 second: index order, not
    // JSON order, has to decide that the DELETE wins.
    decide: [JSON.stringify({ decisions: [
      { candidate: 1, op: "UPDATE", target_id: target.id, text: "这条记忆其实是错的" },
      { candidate: 0, op: "DELETE", target_id: target.id, reason: "内容错误" },
    ] })],
  });
  const embed = embedFor({
    "这条记忆不成立": vec([1, 0, 0, 0]),
    "这条记忆其实是错的": vec([0, 1, 0, 0]),
  });
  const result = await engineFor(db, llm, embed, { retries: 0 }).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.deleted, 1);
  assert.equal(result.updated, 0);
  assert.equal(result.noop, 1);
  assert.equal(getKnowledge(db, target.id), null);
  assert.deepEqual(listKnowledgeAudit(db).map((row) => row.op), ["delete"]);
});

test("distinct targets still apply every decision", async (t) => {
  const db = makeStore(t);
  const first = insertKnowledge(db, { scope: "--p--", text: "用 npm 安装依赖", type: "procedure", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const second = insertKnowledge(db, { scope: "--p--", text: "构建用 make", type: "procedure", embedding: vec([0, 1, 0, 0]), embedVer: "v1" });
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "安装依赖用 npm", type: "procedure" }, { text: "构建用 cmake", type: "procedure" }] })],
    decide: [JSON.stringify({ decisions: [
      { candidate: 0, op: "UPDATE", target_id: first.id, text: "安装依赖用 pnpm" },
      { candidate: 1, op: "UPDATE", target_id: second.id, text: "构建用 cmake" },
    ] })],
  });
  const warns = [];
  const embed = embedFor({
    "安装依赖用 npm": vec([1, 0, 0, 0]),
    "构建用 cmake": vec([0, 1, 0, 0]),
    "安装依赖用 pnpm": vec([1, 0, 0, 0]),
  });
  const result = await engineFor(db, llm, embed, { retries: 0 }, loggerFor(warns)).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.updated, 2);
  assert.equal(result.noop, 0);
  assert.equal(getKnowledge(db, first.id).text, "安装依赖用 pnpm");
  assert.equal(getKnowledge(db, second.id).text, "构建用 cmake");
  assert.deepEqual(warns, []);
});

test("a duplicate target reintroduced by a decision retry is rejected at apply time", async (t) => {
  const db = makeStore(t);
  const target = insertKnowledge(db, { scope: "--p--", text: "用 npm 安装依赖", type: "procedure", embedding: vec([1, 0, 0, 0]), embedVer: "v1" });
  const llm = fakeLlm({
    extract: [JSON.stringify({ facts: [{ text: "安装依赖用 npm", type: "procedure" }, { text: "安装依赖需要 pnpm", type: "procedure" }] })],
    decide: [
      // First attempt claims the target twice, so it is retried; the retry only
      // answers for candidate 1, leaving two decisions for the same target in
      // the merged map that the per-response check could not see.
      JSON.stringify({ decisions: [
        { candidate: 0, op: "UPDATE", target_id: target.id, text: "安装依赖用 pnpm" },
        { candidate: 1, op: "UPDATE", target_id: target.id, text: "安装依赖必须用 pnpm" },
      ] }),
      JSON.stringify({ decisions: [
        { candidate: 1, op: "UPDATE", target_id: target.id, text: "安装依赖必须用 pnpm" },
      ] }),
    ],
  });
  const warns = [];
  const embed = embedFor({
    "安装依赖用 npm": vec([1, 0, 0, 0]),
    "安装依赖需要 pnpm": vec([0, 1, 0, 0]),
    "安装依赖用 pnpm": vec([1, 0, 0, 0]),
  });
  const result = await engineFor(db, llm, embed, {}, loggerFor(warns)).run({ sessionId: "s1", scope: "--p--", turns: [TURN] });
  assert.equal(result.updated, 1);
  assert.equal(result.noop, 1);
  assert.equal(getKnowledge(db, target.id).text, "安装依赖用 pnpm");
  assert.equal(warns.length, 1);
  assert.match(warns[0], /duplicate target/);
});

function addTurnRow(db, seq, session = "s1") {
  putTurn(db, {
    harness: "dsh",
    session_id: session,
    turn_key: "t" + seq,
    seq,
    project: "--p--",
    cwd: "/tmp/p",
    ts: 1000 + seq,
    user_text: "u" + seq,
    asst_text: "a" + seq,
    text: "u" + seq + "\n\na" + seq,
  });
}

function headerLog(provider = "p", model = "m", reasoningEffort = undefined) {
  const config = { provider, model };
  if (reasoningEffort) config.reasoningEffort = reasoningEffort;
  return [{ type: "request/header", data: { header: { config } } }];
}

test("planDistillRun waits for the threshold, reads the route and respects the cursor", (t) => {
  const db = makeStore(t);
  const config = { distillEveryTurns: 2, distillWindowTurns: 8 };
  addTurnRow(db, 1);
  assert.equal(planDistillRun({ db, config, session: { log: headerLog() }, sessionId: "s1", scopeFallback: "--x--" }), null);
  addTurnRow(db, 2);
  const plan = planDistillRun({ db, config, session: { log: headerLog("p", "m", "high") }, sessionId: "s1", scopeFallback: "--x--" });
  assert.equal(plan.turns.length, 2);
  // The current workspace owns the atoms; the turn project is only a fallback.
  assert.equal(plan.scope, "--x--");
  assert.deepEqual(plan.turns.map((row) => row.seq), [1, 2]);
  assert.deepEqual(plan.route, { provider: "p", model: "m" }, "session reasoning effort must not be inherited");
  assert.equal(plan.lastSeq, 2);
  assert.equal(plan.budgetWarning, null);
  setDistillCursor(db, "s1", 2);
  assert.equal(planDistillRun({ db, config, session: { log: headerLog() }, sessionId: "s1", scopeFallback: "--x--" }), null);
});

test("planDistillRun reports a missing route, honors overrides and trims the window", (t) => {
  const db = makeStore(t);
  addTurnRow(db, 1);
  addTurnRow(db, 2);
  const config = { distillEveryTurns: 2, distillWindowTurns: 2 };
  const missing = planDistillRun({ db, config, session: { log: [] }, sessionId: "s1" });
  assert.equal(missing.skipped, "no-route");
  addTurnRow(db, 3);
  addTurnRow(db, 4);
  const override = planDistillRun({
    db,
    config: { ...config, distillProvider: "px", distillModel: "mx", distillReasoningEffort: "low" },
    session: { log: [] },
    sessionId: "s1",
  });
  assert.deepEqual(override.route, { provider: "px", model: "mx", reasoningEffort: "low" });
  // Oldest-first window: with no cursor the two oldest turns come first.
  assert.deepEqual(override.turns.map((row) => row.seq), [1, 2]);
});

test("planDistillRun takes the oldest undistilled window and walks the backlog forward", (t) => {
  const db = makeStore(t);
  // Full-size turns so the default budget covers five of the eight window slots.
  for (let seq = 1; seq <= 20; seq += 1) {
    const user = "用".repeat(1400) + String(seq);
    putTurn(db, { harness: "dsh", session_id: "s1", turn_key: "t" + seq, seq, project: "--p--", cwd: "/tmp/p", ts: 1000 + seq, user_text: user, asst_text: "", text: user });
  }
  const config = { distillEveryTurns: 5, distillWindowTurns: 8 };
  const plan = (cursor) => {
    setDistillCursor(db, "s1", cursor);
    return planDistillRun({ db, config, session: { log: headerLog() }, sessionId: "s1", scopeFallback: "--p--" });
  };
  const first = plan(0);
  assert.deepEqual(first.turns.map((row) => row.seq), [1, 2, 3, 4, 5, 6, 7, 8]);
  assert.equal(first.lastSeq, 8);
  // Full text covers all eight turns, so one run advances the cursor to 8 and
  // the next run continues at 9 instead of jumping to the newest turns.
  setDistillCursor(db, "s1", 0);
  const window = buildWindow(plan(0).turns, { maxCharsPerTurn: DEFAULT_DISTILL_CONFIG.windowMaxCharsPerTurn, maxTotalChars: DEFAULT_DISTILL_CONFIG.windowMaxTotalChars });
  assert.equal(window.coveredSeq, 8);
  assert.deepEqual(plan(window.coveredSeq).turns.map((row) => row.seq), [9, 10, 11, 12, 13, 14, 15, 16]);
  assert.equal(plan(16), null);
});

test("planDistillRun defaults to the five oldest undistilled turns", (t) => {
  const db = makeStore(t);
  for (let seq = 1; seq <= 10; seq += 1) addTurnRow(db, seq);
  const plan = planDistillRun({ db, config: { distillEveryTurns: 5 }, session: { log: headerLog() }, sessionId: "s1", scopeFallback: "--p--" });
  assert.deepEqual(plan.turns.map((row) => row.seq), [1, 2, 3, 4, 5]);
  assert.equal(plan.budgetWarning, null);
});

test("planDistillRun prefers the current workspace and falls back to the turn project", (t) => {
  const db = makeStore(t);
  addTurnRow(db, 1);
  addTurnRow(db, 2);
  const config = { distillEveryTurns: 2 };
  const preferred = planDistillRun({ db, config, session: { log: headerLog() }, sessionId: "s1", scopeFallback: "--ws--" });
  assert.equal(preferred.scope, "--ws--");
  const fallback = planDistillRun({ db, config, session: { log: headerLog() }, sessionId: "s1", scopeFallback: "" });
  assert.equal(fallback.scope, "--p--");
  // Older rows may carry no project at all; never store an empty scope.
  putTurn(db, { harness: "dsh", session_id: "s9", turn_key: "t1", seq: 1, project: null, ts: 1, user_text: "u", asst_text: "a", text: "u\n\na" });
  const global = planDistillRun({ db, config: { distillEveryTurns: 1 }, session: { log: headerLog() }, sessionId: "s9", scopeFallback: "" });
  assert.equal(global.scope, "global");
});

test("planDistillRun warns when the window budget cannot cover everyTurns", (t) => {
  const db = makeStore(t);
  for (let seq = 1; seq <= 5; seq += 1) addTurnRow(db, seq);
  const config = { distillEveryTurns: 5, distillWindowTurns: 8 };
  const plan = (overrides = {}) => planDistillRun({ db, config: { ...config, ...overrides }, session: { log: headerLog() }, sessionId: "s1" });
  assert.equal(plan().budgetWarning, null);
  // A positive cap still reports a tight budget; 0 means no cap.
  const tight = plan({ windowMaxCharsPerTurn: 1500, windowMaxTotalChars: 7000 });
  assert.match(tight.budgetWarning, /7000/);
  assert.match(tight.budgetWarning, /5/);
});
