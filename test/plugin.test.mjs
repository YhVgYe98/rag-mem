import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { createPreStepHandler } from "../lib/injection.mjs";
import { Config, apply, inject } from "../lib/index.js";
import { normalizeConfig } from "../lib/config.mjs";
import { insertKnowledge, updateKnowledge } from "../lib/knowledge.mjs";

test("v2 startup declares every service it reads", () => {
  assert.ok(inject.includes("systemPrompt"), "reading ctx.systemPrompt without inject throws inside cordis");
});

// The capture path is pure bookkeeping and the injection channel runs on
// injected fakes, so the whole file runs without model files.

function fakeCtx() {
  const registered = new Map();
  const ctx = {
    handlers: new Map(),
    handlerOptions: new Map(),
    registered,
    effects: [],
    logger: { info() {}, warn() {} },
  };
  ctx.tools = { register: (tool) => registered.set(tool.name, tool) };
  ctx.on = (name, cb, options) => {
    ctx.handlers.set(name, cb);
    ctx.handlerOptions.set(name, options);
  };
  // cordis calls the effect body immediately and keeps whatever it returns as
  // the disposer; the fake records it so a test can run teardown.
  ctx.effect = (fn) => {
    const dispose = fn();
    ctx.effects.push(dispose);
    return dispose;
  };
  return ctx;
}

async function boot(overrides = {}) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-"));
  const ctx = fakeCtx();
  const { apply } = await import("../lib/index.js");
  // Point the models at a missing directory: warmup then fails quietly, which is
  // exactly how the plugin degrades when the engine cannot start.
  await apply(ctx, {
    storageDir: dir,
    embedDir: path.join(dir, "missing-embedder"),
    rerankDir: path.join(dir, "missing-reranker"),
    threads: 1,
    ...overrides,
  });
  const session = { id: "sess-test", header: { cwd: "/home/yang-work" }, log: [] };
  let seq = 0;
  const emit = (type, data, time = 1000, surfaceOp) => {
    seq += 1;
    const event = { type, seq, time, data };
    if (surfaceOp) event.surfaceOp = surfaceOp;
    session.log.push(event);
    ctx.handlers.get("session/event")(session, event);
    return event;
  };
  const db = new DatabaseSync(path.join(dir, "memory.db"));
  return { ctx, session, emit, db, dir };
}

test("seed, cycle, distill and maintenance have grouped config defaults", () => {
  assert.equal(Config.dict.seed.dict.startupK.meta.default, 5);
  assert.equal(Config.dict.seed.dict.rawK.meta.default, 5);
  assert.equal(Config.dict.seed.dict.knowledgeK.meta.default, 5);
  assert.equal(Config.dict.cycle.dict.raw.dict.everyTurns.meta.default, 1);
  assert.equal(Config.dict.cycle.dict.raw.dict.k.meta.default, 5);
  assert.equal(Config.dict.cycle.dict.knowledge.dict.everyTurns.meta.default, 2);
  assert.equal(Config.dict.cycle.dict.knowledge.dict.k.meta.default, 5);
  assert.equal(Config.dict.cycle.dict.knowledge.dict.rerank.meta.default, true);
  assert.equal(Config.dict.cycle.dict.knowledge.dict.minScore.meta.default, 0);
  assert.equal(Config.dict.maintenance.dict.feedback.dict.likeHalfLifeDays.meta.default, 30);
  assert.equal(Config.dict.cycle.dict.knowledge.dict.review.dict.reasoningEffort.meta.default, "low");
  assert.equal(Config.dict.distill.dict.maxChars.meta.default, 160);
  assert.equal(Config.dict.core.dict.admission.meta.default, "llm-review");
  assert.equal(Config.dict.inject.dict.admission.meta.default, "all");
  assert.equal(Config.dict.inject.dict.l1MinScore.meta.default, 0);
  assert.equal(Config.dict.inject.dict.l0MinScore.meta.default, 0);
});

test("v2 first-turn and conversation injection counts normalize independently", () => {
  const cfg = normalizeConfig({
    designVersion: 2,
    inject: { l1MaxItems: 4, l0MaxItems: 5, seedL1MaxItems: 1, seedL0MaxItems: 2, everyTurns: 4 },
  });
  assert.equal(cfg.injectL1MaxItems, 4);
  assert.equal(cfg.injectL0MaxItems, 5);
  assert.equal(cfg.injectSeedL1MaxItems, 1);
  assert.equal(cfg.injectSeedL0MaxItems, 2);
  assert.equal(cfg.injectEveryTurns, 4);
  assert.equal(cfg.injectSeedL1MaxItems, 1);
  assert.equal(cfg.injectSeedL0MaxItems, 2);

  const fallback = normalizeConfig({ designVersion: 2, inject: { l1MaxItems: 6, l0MaxItems: 7 } });
  assert.equal(fallback.injectSeedL1MaxItems, 6);
  assert.equal(fallback.injectSeedL0MaxItems, 7);
  assert.equal(fallback.injectEveryTurns, 1);

  const disabledSeed = normalizeConfig({ designVersion: 2, inject: { seedL1MaxItems: 0, seedL0MaxItems: 0 } });
  assert.equal(disabledSeed.injectSeedL1MaxItems, 0);
  assert.equal(disabledSeed.injectSeedL0MaxItems, 0);
});

test("admission policies normalize from grouped and flat config", () => {
  const grouped = normalizeConfig({
    designVersion: 2,
    core: { admission: "evidence" },
    inject: { admission: "threshold", l1MinScore: 0.25, l0MinScore: 0.5 },
  });
  assert.equal(grouped.coreAdmission, "evidence");
  assert.equal(grouped.injectAdmission, "threshold");
  assert.equal(grouped.injectL1MinScore, 0.25);
  assert.equal(grouped.injectL0MinScore, 0.5);

  const flat = normalizeConfig({ designVersion: 2, coreAdmission: "evidence", injectAdmission: "threshold", injectL1MinScore: 1, injectL0MinScore: 2 });
  assert.equal(flat.coreAdmission, "evidence");
  assert.equal(flat.injectAdmission, "threshold");
  assert.equal(flat.injectL1MinScore, 1);
  assert.equal(flat.injectL0MinScore, 2);

  const invalid = normalizeConfig({ injectAdmission: "bogus", coreAdmission: "bogus", injectL1MinScore: "x" });
  assert.equal(invalid.injectAdmission, "all");
  assert.equal(invalid.coreAdmission, "llm-review");
  assert.equal(invalid.injectL1MinScore, 0);
});

test("count fields reject fractions and flat keys are normalized", () => {
  assert.throws(() => Config({ designVersion: 2, core: { maxItems: 2.5 } }), /multiple of 1/);
  assert.throws(() => Config({ designVersion: 2, pipeline: { startupMaxSessions: 2.5 } }), /multiple of 1/);
  const flat = normalizeConfig({
    designVersion: 2,
    coreMaxItems: 50,
    coreCandidateItems: 0,
    pipelineStartupMaxSessions: 2.5,
    injectL1Candidates: 4.9,
    injectEveryTurns: 0,
  });
  assert.equal(flat.coreMaxItems, 24);
  assert.equal(flat.coreCandidateItems, 1);
  assert.equal(flat.pipelineStartupMaxSessions, 2);
  assert.equal(flat.injectL1Candidates, 4);
  assert.equal(flat.injectEveryTurns, 1);
  assert.equal(normalizeConfig({ designVersion: 2, coreMaxItems: 23.5 }).coreMaxItems, 23);
});

test("grouped config is normalized to the runtime shape", () => {
  const cfg = normalizeConfig({
    seed: { startupK: 1, rawK: 2, knowledgeK: 3 },
    cycle: {
      maxChars: 1234,
      raw: { everyTurns: 3, k: 4, minScore: 2 },
      knowledge: { everyTurns: 5, k: 6, minScore: 0.1, review: { timeoutMs: 1000 } },
    },
    distill: { maxChars: 42, everyTurns: 7 },
    maintenance: { feedback: { likeHalfLifeDays: 7 }, index: { threads: 1 } },
  });
  assert.equal(cfg.startBlockK, 1);
  assert.equal(cfg.seedK, 2);
  assert.equal(cfg.knowledgeSeedK, 3);
  assert.equal(cfg.injectMaxChars, 1234);
  assert.equal(cfg.perTurnEveryTurns, 3);
  assert.equal(cfg.perTurnK, 4);
  assert.equal(cfg.minScore, 2);
  assert.equal(cfg.knowledgeEveryTurns, 5);
  assert.equal(cfg.knowledgeK, 6);
  assert.equal(cfg.knowledgeMinScore, 0.1);
  assert.equal(cfg.reviewTimeoutMs, 1000);
  assert.equal(cfg.distillMaxChars, 42);
  assert.equal(cfg.distillEveryTurns, 7);
  assert.equal(cfg.likeHalfLifeDays, 7);
  assert.equal(cfg.threads, 1);
});

test("flat legacy config keys remain accepted by normalizeConfig", () => {
  const cfg = normalizeConfig({ perTurnK: 2, knowledgeEveryTurns: 4, autoInject: false });
  assert.equal(cfg.perTurnK, 2);
  assert.equal(cfg.knowledgeEveryTurns, 4);
  assert.equal(cfg.autoInject, false);
});

test("Config validation keeps explicit legacy keys instead of grouped defaults", () => {
  // cordis validates the profile through Config, which fills every grouped
  // default. A legacy flat profile must still arrive with its own values.
  const validated = Config({
    threads: 7,
    perTurnK: 2,
    seedK: 1,
    storageDir: "/tmp/dsh-memory-legacy",
    distillEnabled: false,
    autoInject: false,
  });
  const cfg = normalizeConfig(validated);
  assert.equal(cfg.threads, 7);
  assert.equal(cfg.perTurnK, 2);
  assert.equal(cfg.seedK, 1);
  assert.equal(cfg.storageDir, "/tmp/dsh-memory-legacy");
  assert.equal(cfg.distillEnabled, false);
  assert.equal(cfg.autoInject, false);
});

test("a grouped config survives Config validation", () => {
  const validated = Config({
    seed: { rawK: 3 },
    cycle: { raw: { k: 2 }, knowledge: { everyTurns: 7 } },
    maintenance: { index: { threads: 2 } },
  });
  const cfg = normalizeConfig(validated);
  assert.equal(cfg.seedK, 3);
  assert.equal(cfg.perTurnK, 2);
  assert.equal(cfg.knowledgeEveryTurns, 7);
  assert.equal(cfg.threads, 2);
  // Untouched fields keep the grouped defaults.
  assert.equal(cfg.startBlockK, 5);
  assert.equal(cfg.knowledgeSeedK, 5);
});

test("seed and cycle switches are independent", () => {
  // cycle.enabled=false only stops the recurring channels; the one-time seed
  // (including the startup block) still runs.
  const noCycle = normalizeConfig({ cycle: { enabled: false } });
  assert.equal(noCycle.autoInject, true);
  assert.equal(noCycle.cycleEnabled, false);

  const noSeed = normalizeConfig({ seed: { enabled: false } });
  assert.equal(noSeed.autoInject, false);

  // cycle.knowledge.enabled only stops the recurring channel, mirroring
  // cycle.raw.enabled; the one-time seed knowledge and startup block survive.
  const noCycleKnowledge = normalizeConfig({ cycle: { knowledge: { enabled: false } } });
  assert.equal(noCycleKnowledge.knowledgeAutoInject, true);
  assert.equal(noCycleKnowledge.cycleKnowledgeEnabled, false);
  assert.equal(noCycleKnowledge.startBlockK, 5);
  assert.equal(noCycleKnowledge.knowledgeSeedK, 5);
  assert.equal(noCycleKnowledge.knowledgeK, 0);
});

test("memory_search exposes history and reviewed knowledge as separate sections", async () => {
  const { ctx } = await boot();
  const tool = ctx.registered.get("memory_search");
  assert.ok(tool.output.schema.properties.knowledge);
  assert.ok(tool.output.schema.required.includes("knowledge"));
  const meta = tool.output.presentationMeta({}, { items: [{ turn_id: 7 }], knowledge: [{ id: "k1" }] });
  assert.deepEqual(meta, { turns: [7], knowledge: ["k1"] });
  const rendered = tool.output.render({}, {
    items: [],
    knowledge: [{ id: "k1", type: "fact", text: "use pnpm", context: "workspace", created_at: INJECT_TS }],
  });
  assert.match(rendered[0].text, /no matching history/);
  assert.match(rendered[0].text, /\[knowledge\]/);
  assert.match(rendered[0].text, /use pnpm/);
  assert.match(rendered[0].text, /2026-01-02/);
});

const userEvent = (id, text) => ({ id, role: "user", content: [{ type: "text", text }], source: { kind: "user" } });
const assistantEvent = (text) => ({ message: { role: "assistant", content: [{ type: "text", text }], source: { kind: "model" } } });

test("memory_search degrades to empty sections when the engine/index is unavailable", async () => {
  const { ctx } = await boot();
  const tool = ctx.registered.get("memory_search");
  const result = await tool.execute({ query: "anything", k: 3 }, {
    agent: { session: { id: "sess-test", header: { cwd: "/home/yang-work" }, log: [] } },
    signal: new AbortController().signal,
  });
  assert.deepEqual(result.items, []);
  assert.deepEqual(result.knowledge, []);
});

test("capture stores one row per completed turn", async () => {
  const { ctx, emit, db } = await boot();
  emit("turn/start", { turn: 1 }, 1000);
  emit("user/message", userEvent("u1", "hello"), 1001);
  emit("assistant/message", assistantEvent("hi there"), 1002);
  emit("turn/end", { turn: 1 }, 1003);

  const row = db.prepare("SELECT * FROM turn").get();
  assert.equal(row.harness, "dsh");
  assert.equal(row.session_id, "sess-test");
  assert.equal(row.turn_key, "u1");
  assert.equal(row.project, "--home-yang-work--");
  assert.match(row.text, /hello/);
  assert.match(row.text, /hi there/);
  assert.deepEqual([...ctx.registered.keys()].sort(), ["memory_forget", "memory_search"]);
});

test("only conversational user messages start a turn", async () => {
  const { emit, db } = await boot();
  emit("turn/start", { turn: 1 }, 1000);
  // Runtime context / time context / skill catalog also arrive as user-role
  // messages; none of them may claim the turn key.
  emit("user/message", { id: "ctx", role: "user", content: [{ type: "text", text: "runtime context" }], source: { kind: "runtime-context" } }, 1001);
  emit("user/message", userEvent("u2", "real question"), 1002);
  emit("assistant/message", assistantEvent("answer"), 1003);
  emit("turn/end", { turn: 1 }, 1004);

  const rows = db.prepare("SELECT turn_key, text FROM turn ORDER BY id").all();
  assert.equal(rows.length, 1);
  assert.equal(rows[0].turn_key, "u2");
  assert.doesNotMatch(rows[0].text, /runtime context/);
});

test("a turn span with two user messages yields two rows", async () => {
  const { emit, db } = await boot();
  emit("turn/start", { turn: 7 }, 1000);
  emit("user/message", userEvent("a", "first question"), 1001);
  emit("assistant/message", assistantEvent("first answer"), 1002);
  emit("user/message", userEvent("b", "second question"), 1003);
  emit("assistant/message", assistantEvent("second answer"), 1004);
  emit("turn/end", { turn: 7 }, 1005);

  const rows = db.prepare("SELECT turn_key, seq, user_text, asst_text FROM turn ORDER BY id").all();
  assert.equal(rows.length, 2);
  assert.deepEqual(rows.map((r) => r.turn_key), ["a", "b"]);
  assert.deepEqual(rows.map((r) => r.seq), [1, 2]);
  assert.equal(rows[0].asst_text, "first answer");
  assert.equal(rows[1].asst_text, "second answer");
});

test("a repeated turn key is ignored", async () => {
  const { emit, db } = await boot();
  for (const turn of [1, 2]) {
    emit("turn/start", { turn }, 1000 + turn);
    emit("user/message", userEvent("same", "again"), 1001 + turn);
    emit("assistant/message", assistantEvent("ok"), 1002 + turn);
    emit("turn/end", { turn }, 1003 + turn);
  }
  assert.equal(db.prepare("SELECT COUNT(*) AS c FROM turn").get().c, 1);
});

test("subagent sessions are not captured by default", async () => {
  const { emit, db } = await boot();
  emit("turn/start", { turn: 1 }, 1000);
  emit("user/message", userEvent("u1", "delegated task"), 1001);
  emit("assistant/message", assistantEvent("result"), 1002);
  emit("turn/end", { turn: 1 }, 1003);
  assert.equal(db.prepare("SELECT COUNT(*) AS c FROM turn").get().c, 1);

  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-sub-"));
  const ctx = fakeCtx();
  const { apply } = await import("../lib/index.js");
  await apply(ctx, { storageDir: dir, embedDir: path.join(dir, "missing"), rerankDir: path.join(dir, "missing"), threads: 1 });
  const session = { id: "sub", header: { cwd: "/home/yang-work", origin: "subagent" }, log: [] };
  let seq = 0;
  const subEmit = (type, data) => { seq += 1; const event = { type, seq, time: 1000 + seq, data }; session.log.push(event); ctx.handlers.get("session/event")(session, event); };
  subEmit("turn/start", { turn: 1 });
  subEmit("user/message", userEvent("s1", "delegated task"));
  subEmit("assistant/message", assistantEvent("result"));
  subEmit("turn/end", { turn: 1 });
  const subDb = new DatabaseSync(path.join(dir, "memory.db"));
  assert.equal(subDb.prepare("SELECT COUNT(*) AS c FROM turn").get().c, 0);
});

test("a rewind marker marks the replaced turns rewound", async () => {
  const { emit, db } = await boot();
  emit("turn/start", { turn: 1 }, 1000);
  const user = emit("user/message", userEvent("u1", "branch to retract"), 1001);
  const reply = emit("assistant/message", assistantEvent("retracted answer"), 1002);
  emit("turn/end", { turn: 1 }, 1003);
  assert.equal(db.prepare("SELECT state FROM turn WHERE turn_key = 'u1'").get().state, "active");

  // dsh rewind: an appended user message with a replace surface op; the log is
  // not truncated.
  emit("user/message", { role: "user", content: [{ type: "text", text: "(empty message)" }], source: { kind: "dsh-rewind" } }, 1004, { op: "replace", startSeq: user.seq, endSeq: reply.seq });
  assert.equal(db.prepare("SELECT state FROM turn WHERE turn_key = 'u1'").get().state, "rewound");

  // The new branch re-asks with a new message id; that row stays active.
  emit("turn/start", { turn: 2 }, 1005);
  emit("user/message", userEvent("u2", "branch to retract"), 1006);
  emit("assistant/message", assistantEvent("new answer"), 1007);
  emit("turn/end", { turn: 2 }, 1008);
  const rows = db.prepare("SELECT turn_key, state FROM turn ORDER BY id").all();
  assert.deepEqual(rows.map((r) => [r.turn_key, r.state]), [["u1", "rewound"], ["u2", "active"]]);
});

test("memory_forget soft-deletes a turn", async () => {
  const { ctx, emit, db } = await boot();
  emit("turn/start", { turn: 1 }, 1000);
  emit("user/message", userEvent("u1", "forget me"), 1001);
  emit("assistant/message", assistantEvent("gone"), 1002);
  emit("turn/end", { turn: 1 }, 1003);
  const id = db.prepare("SELECT id FROM turn WHERE turn_key = 'u1'").get().id;

  const tool = ctx.registered.get("memory_forget");
  const result = await tool.execute({ turn_id: id });
  assert.equal(result.forgotten, true);
  assert.equal(db.prepare("SELECT state FROM turn WHERE id = ?").get(id).state, "forgotten");
  const again = await tool.execute({ turn_id: id });
  assert.equal(again.forgotten, false);
  assert.equal(again.already_forgotten, true);
});

test("memory_forget retries knowledge cleanup for an already-forgotten turn", async () => {
  const { ctx, emit, db } = await boot();
  emit("turn/start", { turn: 1 }, 5000);
  emit("user/message", userEvent("u1", "raw already forgotten"), 5001);
  emit("assistant/message", assistantEvent("reply"), 5002);
  emit("turn/end", { turn: 1 }, 5003);
  const id = db.prepare("SELECT id FROM turn WHERE turn_key = 'u1'").get().id;
  db.prepare("UPDATE turn SET state = 'forgotten' WHERE id = ?").run(id);
  insertKnowledge(db, {
    scope: "global",
    text: "atom left after a failed cleanup",
    type: "fact",
    sourceTurns: [id],
    embedding: new Float32Array([1, 0, 0, 0]),
    embedVer: "v1",
  });
  const tool = ctx.registered.get("memory_forget");
  const result = await tool.execute({ turn_id: id });
  assert.equal(result.forgotten, false);
  assert.equal(result.already_forgotten, true);
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM knowledge").get().n, 0);
});

test("memory_forget does not delete atoms for a turn that does not exist", async () => {
  const { ctx, db } = await boot();
  insertKnowledge(db, {
    scope: "global",
    text: "atom sourced from a stale id",
    type: "fact",
    sourceTurns: [999999],
    embedding: new Float32Array([1, 0, 0, 0]),
    embedVer: "v1",
  });
  const tool = ctx.registered.get("memory_forget");
  const result = await tool.execute({ turn_id: 999999 });
  assert.equal(result.forgotten, false);
  assert.equal(result.already_forgotten, false);
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM knowledge").get().n, 1);
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM knowledge_audit").get().n, 0);
});

test("memory_forget keeps atoms that predate a recycled turn id", async () => {
  const { ctx, emit, db } = await boot();
  emit("turn/start", { turn: 1 }, 5000);
  emit("user/message", userEvent("u1", "new turn at a recycled id"), 5001);
  emit("assistant/message", assistantEvent("reply"), 5002);
  emit("turn/end", { turn: 1 }, 5003);
  const id = db.prepare("SELECT id FROM turn WHERE turn_key = 'u1'").get().id;
  // The atom was created before this turn existed, so the id in its evidence
  // list must be a recycled rowid rather than this turn.
  insertKnowledge(db, {
    scope: "global",
    text: "atom older than the current turn",
    type: "fact",
    sourceTurns: [id],
    embedding: new Float32Array([1, 0, 0, 0]),
    embedVer: "v1",
    now: 1000,
  });
  const tool = ctx.registered.get("memory_forget");
  const result = await tool.execute({ turn_id: id });
  assert.equal(result.forgotten, true);
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM knowledge").get().n, 1);
});

test("memory_forget removes an older atom that merged this turn as new evidence", async () => {
  const { ctx, emit, db } = await boot();
  emit("turn/start", { turn: 1 }, 5000);
  emit("user/message", userEvent("u1", "evidence merged later"), 5001);
  emit("assistant/message", assistantEvent("reply"), 5002);
  emit("turn/end", { turn: 1 }, 5003);
  const id = db.prepare("SELECT id FROM turn WHERE turn_key = 'u1'").get().id;
  insertKnowledge(db, {
    scope: "global",
    text: "older atom later merged with this turn",
    type: "fact",
    sourceTurns: [id - 1],
    embedding: new Float32Array([1, 0, 0, 0]),
    embedVer: "v1",
    now: 1000,
  });
  // Distillation merges the new turn into the older atom without recreating it;
  // updated_at moves past the turn, so the rowid guard must not skip it.
  const knowledgeId = db.prepare("SELECT id FROM knowledge").get().id;
  updateKnowledge(db, knowledgeId, {
    text: "older atom later merged with this turn",
    sourceTurns: [id - 1, id],
    now: 6000,
  });
  const tool = ctx.registered.get("memory_forget");
  const result = await tool.execute({ turn_id: id });
  assert.equal(result.forgotten, true);
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM knowledge").get().n, 0);
});

test("memory_forget also removes derived atoms sourced from the turn", async () => {
  const { ctx, emit, db } = await boot();
  emit("turn/start", { turn: 1 }, 1000);
  emit("user/message", userEvent("u1", "password is hunter2"), 1001);
  emit("assistant/message", assistantEvent("noted"), 1002);
  emit("turn/end", { turn: 1 }, 1003);
  const id = db.prepare("SELECT id FROM turn WHERE turn_key = 'u1'").get().id;
  insertKnowledge(db, {
    scope: "global",
    text: "密码是 hunter2",
    type: "fact",
    sourceTurns: [id],
    embedding: new Float32Array([1, 0, 0, 0]),
    embedVer: "v1",
  });
  insertKnowledge(db, { scope: "global", text: "unrelated atom", type: "fact", sourceTurns: [id + 1], embedding: new Float32Array([1, 0, 0, 0]), embedVer: "v1" });

  const tool = ctx.registered.get("memory_forget");
  const result = await tool.execute({ turn_id: id });
  assert.equal(result.forgotten, true);
  const atoms = db.prepare("SELECT text FROM knowledge").all().map((row) => row.text);
  assert.deepEqual(atoms, ["unrelated atom"]);
  const audit = db.prepare("SELECT op, reason FROM knowledge_audit ORDER BY id DESC").get();
  assert.equal(audit.op, "delete");
  assert.equal(audit.reason, "source turn forgotten");
});

test("apply wires the injected pre-step handler as a prepended listener", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-wire-"));
  const ctx = fakeCtx();
  await apply(ctx, {
    storageDir: dir,
    embedDir: path.join(dir, "missing-embedder"),
    rerankDir: path.join(dir, "missing-reranker"),
    threads: 1,
  });
  assert.equal(typeof ctx.handlers.get("agent/pre-step"), "function");
  assert.deepEqual(ctx.handlerOptions.get("agent/pre-step"), { prepend: true });
});

test("apply registers teardown through ctx.effect instead of a dispose event", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-life-"));
  const ctx = fakeCtx();
  await apply(ctx, {
    storageDir: dir,
    embedDir: path.join(dir, "missing-embedder"),
    rerankDir: path.join(dir, "missing-reranker"),
    threads: 1,
  });
  // cordis v4 has no "dispose" event, so a listener registered there is dead
  // code: the interval, the in-flight indexer and the SQLite handle leak on
  // unload. Teardown must be an effect instead.
  assert.equal(ctx.handlers.has("dispose"), false);
  assert.equal(ctx.effects.length, 1);
  // Teardown can be reached twice on reload paths; a second call must be a
  // no-op (closing an already closed DB would throw).
  await ctx.effects[0]();
  await ctx.effects[0]();
});

// ----------------------------------------------------------------- injection
// The pre-step handler is exercised through createPreStepHandler with fake
// retrieval, embedding and reranking: no model files are loaded and no engine
// inference runs.

const INJECT_TS = Date.UTC(2026, 0, 2, 12);

function injectionCfg(overrides = {}) {
  return {
    seedK: 2,
    perTurnK: 5,
    knowledgeSeedK: 2,
    knowledgeK: 4,
    knowledgeAutoInject: true,
    knowledgeMinScore: 0,
    knowledgeRerank: true,
    minScore: 1,
    injectMaxChars: 4000,
    startBlockK: 0,
    knowledgeEveryTurns: 2,
    cycleEnabled: true,
    seedEnabled: true,
    redact: false,
    injectSubagents: false,
    anchorQuery: true,
    anchorBelowChars: 8,
    anchorMaxChars: 600,
    ...overrides,
  };
}

const humanMessage = (text) => ({ id: "u-current", role: "user", content: [{ type: "text", text }], source: { kind: "user" } });

function turnHit(id, text, score = 3) {
  return { turn_id: id, session_id: "other-session", harness: "dsh", project: "new", ts: INJECT_TS, text, score, truncated: false };
}

function atom(id, text, score = 0.9) {
  return { id, scope: "--home-yang-work--", text, type: "fact", context: null, createdAt: INJECT_TS, updatedAt: INJECT_TS, embedVer: "hs-embed-1-onnx", score };
}

// A log that already carries one injected memory block: injectionState then
// reports the session as seeded and remembers the turns/atoms it served.
function injectedLog({ turns = [], knowledge = [], knowledgeAt = null, rawAt = null, pending = false, pendingSource = null, startupPending = false } = {}) {
  const source = { kind: "memory", form: "recall", version: 1, turns };
  if (knowledge.length > 0) source.knowledge = knowledge;
  if (knowledgeAt !== null) source.knowledgeAt = knowledgeAt;
  if (rawAt !== null) source.rawAt = rawAt;
  if (pending) source.knowledgePending = true;
  if (pendingSource) source.knowledgePendingSource = pendingSource;
  if (startupPending) source.startupPending = true;
  return [{ type: "user/message", seq: 1, data: { source } }];
}

function humanTurnLog(n, startSeq = 2) {
  return Array.from({ length: n }, (_, index) => ({
    type: "user/message",
    seq: startSeq + index,
    data: { id: "u" + index, source: { kind: "user" }, content: [{ type: "text", text: "turn " + index }] },
  }));
}

async function runPreStep({ cfg = {}, log = [], prompt = "how do I rebuild the vector index", search = async () => [], knowledge = () => [], reranker = null, reviewer = null, startup = () => [], warm = async () => {}, modelSelection = undefined, fixture = null } = {}) {
  if (fixture) {
    const result = await fixture.handler({
      agent: fixture.agent,
      messages: fixture.decision.messages,
      step: 1,
      signal: fixture.signal,
      modelSelection: fixture.modelSelection,
    }, async () => fixture.decision);
    return { result, decision: fixture.decision, calls: fixture.calls, fixture };
  }
  const calls = { search: [], knowledge: [], rerank: [], embed: [], review: [], startup: [], likes: [], warnings: [] };
  const deps = {
    name: "memory",
    cfg: injectionCfg(cfg),
    logger: { info() {}, warn: (message) => calls.warnings.push(message) },
    // turnMetaByIds() is the only handler-side use of the store; with no turns
    // it returns an empty map and never touches the index.
    db: { prepare: () => ({ all: () => [] }) },
    embedVer: "hs-embed-1-onnx",
    warnOnce: (key, message) => calls.warnings.push(message),
    warm,
    ensureEmbedder: async () => ({
      embed: async (texts) => {
        calls.embed.push(texts);
        return texts.map(() => ({ vec: [1, 0, 0] }));
      },
    }),
    ensureReranker: async () => reranker ?? {
      score: async (pairs) => {
        calls.rerank.push(pairs);
        return pairs.map(() => 3);
      },
    },
    search: async (query, k, withRerank, options) => {
      calls.search.push({ query, k, withRerank, options });
      return search(query, k, withRerank, options);
    },
    searchKnowledge: (db, options) => {
      calls.knowledge.push(options);
      return knowledge(db, options);
    },
    reviewKnowledge: async (payload) => {
      calls.review.push(payload);
      return reviewer ? reviewer(payload) : payload.candidates;
    },
    startupKnowledge: async (options) => {
      calls.startup.push(options);
      return startup(options);
    },
    recordKnowledgeLikes: (items, options) => {
      calls.likes.push({ ids: items.map((item) => item.id), ...options });
    },
  };
  const handler = createPreStepHandler(deps);
  const decision = { kind: "step", messages: [humanMessage(prompt)] };
  const agent = { session: { id: "sess-test", header: { cwd: "/home/yang-work" }, log } };
  const signal = new AbortController().signal;
  const result = await handler({ agent, messages: decision.messages, step: 1, signal, modelSelection }, async () => decision);
  return { result, decision, calls, fixture: { handler, decision, agent, signal, modelSelection, calls } };
}

test("pre-step injects seedK passages and knowledgeSeedK atoms on a fresh session", async () => {
  const hits = Array.from({ length: 8 }, (_, i) => turnHit(i + 1, "passage " + (i + 1) + " about rebuilding the vector index"));
  const atoms = Array.from({ length: 8 }, (_, i) => atom("k" + (i + 1), "durable atom " + (i + 1)));
  const { result, calls } = await runPreStep({
    search: async (_query, k) => hits.slice(0, k),
    knowledge: (_db, { k }) => atoms.slice(0, Math.min(k, atoms.length)),
  });
  assert.equal(calls.search.length, 1);
  assert.equal(calls.search[0].k, 2);
  assert.equal(calls.knowledge.length, 1);
  assert.equal(calls.knowledge[0].k, 10);
  assert.deepEqual(calls.knowledge[0].scopes, ["--home-yang-work--", "global"]);
  assert.equal(calls.knowledge[0].embedVer, "hs-embed-1-onnx");

  assert.equal(result.messages.length, 2);
  const injected = result.messages.at(-1);
  assert.equal(injected.role, "user");
  assert.deepEqual(injected.source, { kind: "memory", form: "recall", version: 1, turns: [1, 2], turnIndex: 1, rawAt: 1, knowledge: ["k1", "k2"], knowledgeAt: 1 });
  const text = injected.content.filter((b) => b.type === "text").map((b) => b.text).join("");
  assert.match(text, /^\[memory\] /);
  assert.match(text, /\n\n\[knowledge\] /);
});

test("cycle.enabled=false keeps the one-time seed but stops later channels", async () => {
  const hits = Array.from({ length: 8 }, (_, i) => turnHit(i + 1, "seed passage " + (i + 1)));
  const atoms = Array.from({ length: 4 }, (_, i) => atom("k" + (i + 1), "seed atom " + (i + 1)));
  const seed = await runPreStep({
    cfg: { cycleEnabled: false, seedK: 2, knowledgeSeedK: 1, startBlockK: 1, perTurnK: 2, knowledgeK: 2 },
    search: async (_query, k) => hits.slice(0, k),
    knowledge: (_db, { k }) => atoms.slice(0, Math.min(k, atoms.length)),
    startup: () => [atom("s1", "startup atom")],
  });
  assert.equal(seed.calls.search[0].k, 2);
  assert.equal(seed.calls.knowledge.length, 1);
  const injected = seed.result.messages.at(-1);
  assert.equal(injected.source.turns.length, 2);
  assert.deepEqual(injected.source.startBlock, ["s1"]);
  assert.deepEqual(injected.source.knowledge, ["k1"]);

  const later = await runPreStep({
    cfg: { cycleEnabled: false, seedK: 2, knowledgeSeedK: 1, perTurnK: 2, knowledgeK: 2, knowledgeEveryTurns: 1, perTurnEveryTurns: 1 },
    log: [...injectedLog({ turns: [40], knowledge: ["k1"], knowledgeAt: 0, rawAt: 0 }), ...humanTurnLog(3)],
    search: async (_query, k) => hits.slice(0, k),
    knowledge: (_db, { k }) => atoms.slice(0, Math.min(k, atoms.length)),
  });
  assert.equal(later.result.messages.length, 1);
  assert.equal(later.calls.search.length, 0);
  assert.equal(later.calls.knowledge.length, 0);
});

test("cycleKnowledgeEnabled=false keeps seed knowledge but stops periodic refresh", async () => {
  const atoms = [atom("k1", "seed knowledge")];
  const seed = await runPreStep({
    cfg: { cycleKnowledgeEnabled: false, seedK: 0, knowledgeSeedK: 1, startBlockK: 1, knowledgeK: 2, perTurnK: 0 },
    knowledge: (_db, { k }) => atoms.slice(0, Math.min(k, atoms.length)),
    startup: () => [atom("s1", "startup")],
  });
  const injected = seed.result.messages.at(-1);
  assert.deepEqual(injected.source.startBlock, ["s1"]);
  assert.deepEqual(injected.source.knowledge, ["k1"]);

  const later = await runPreStep({
    cfg: { cycleKnowledgeEnabled: false, seedK: 0, knowledgeSeedK: 1, knowledgeK: 2, perTurnK: 0, knowledgeEveryTurns: 1 },
    log: [...injectedLog({ turns: [], knowledge: ["k1"], knowledgeAt: 0, rawAt: 0 }), ...humanTurnLog(3)],
    knowledge: () => atoms,
  });
  assert.equal(later.result.messages.length, 1);
  assert.equal(later.calls.knowledge.length, 0);
});

test("pre-step uses perTurnK and knowledgeK once the session was seeded", async () => {
  const hits = Array.from({ length: 8 }, (_, i) => turnHit(i + 1, "passage " + (i + 1) + " about rebuilding the vector index"));
  const atoms = Array.from({ length: 8 }, (_, i) => atom("k" + (i + 1), "durable atom " + (i + 1)));
  const { result, calls } = await runPreStep({
    log: injectedLog({ turns: [40], knowledge: ["k8"] }),
    search: async (_query, k) => hits.slice(0, k),
    knowledge: (_db, { k }) => atoms.slice(0, Math.min(k, atoms.length)),
  });
  assert.equal(calls.search[0].k, 5);
  assert.equal(calls.knowledge[0].k, 12);
  const injected = result.messages.at(-1);
  assert.equal(injected.source.turns.length, 5);
  assert.equal(injected.source.knowledge.length, 4);
  // The atom the session already saw is not served again even though it is a
  // top-scoring candidate.
  assert.equal(injected.source.knowledge.includes("k8"), false);
});

test("raw channel honors everyTurns independently of knowledge cadence", async () => {
  const hits = Array.from({ length: 8 }, (_, i) => turnHit(i + 1, "passage " + (i + 1)));
  const base = { turns: [40], rawAt: 1, knowledgeAt: 100, knowledge: [] };
  const cfg = { perTurnK: 2, perTurnEveryTurns: 3, seedK: 0, knowledgeSeedK: 0, knowledgeK: 0, startBlockK: 0 };
  const skipped = await runPreStep({ log: [...injectedLog(base), ...humanTurnLog(2)], cfg, search: async (_q, k) => hits.slice(0, k) });
  assert.equal(skipped.result.messages.length, 1);
  assert.equal(skipped.calls.search.length, 0);

  const due = await runPreStep({ log: [...injectedLog(base), ...humanTurnLog(3)], cfg, search: async (_q, k) => hits.slice(0, k) });
  assert.equal(due.calls.search.length, 1);
  assert.equal(due.calls.search[0].k, 2);
  assert.equal(due.result.messages.at(-1).source.rawAt, 4);
});

test("pre-step skips automatic recall for a low-signal prompt", async () => {
  const { result, decision, calls } = await runPreStep({ prompt: "继续", search: async () => [turnHit(1, "old passage")] });
  assert.equal(result, decision);
  assert.equal(result.messages.length, 1);
  assert.equal(calls.search.length, 0);
});

test("pre-step drops passages below minScore and keeps the rest", async () => {
  const { result } = await runPreStep({
    cfg: { minScore: 1 },
    search: async () => [turnHit(1, "strong match", 3), turnHit(2, "weak match", 0.5)],
    knowledge: () => [],
  });
  assert.deepEqual(result.messages.at(-1).source.turns, [1]);

  const weak = await runPreStep({
    cfg: { minScore: 1 },
    search: async () => [turnHit(3, "weak match", 0.5), turnHit(4, "weaker match", -2)],
    knowledge: () => [],
  });
  // Nothing survives the gate: the step decision is returned untouched.
  assert.equal(weak.result.messages.length, 1);

  const open = await runPreStep({
    cfg: { minScore: 0 },
    search: async () => [turnHit(5, "weak match", 0.5)],
    knowledge: () => [],
  });
  assert.deepEqual(open.result.messages.at(-1).source.turns, [5]);
});

test("pre-step trims passages to injectMaxChars without dropping the block", async () => {
  const hits = [1, 2, 3].map((id) => turnHit(id, String.fromCharCode(96 + id) + "x".repeat(100)));
  const { result } = await runPreStep({
    cfg: { injectMaxChars: 320 },
    search: async () => hits,
    knowledge: () => [],
  });
  const injected = result.messages.at(-1);
  assert.deepEqual(injected.source.turns, [1]);
  const text = injected.content.map((b) => b.text).join("");
  assert.ok(text.length <= 320, "injected block must fit the budget");
});

test("pre-step trims knowledge only against the shared injectMaxChars budget", async () => {
  const atoms = [1, 2, 3].map((i) => atom("k" + i, "y".repeat(100)));
  const { result } = await runPreStep({
    cfg: { knowledgeSeedK: 3, injectMaxChars: 300 },
    search: async () => [],
    knowledge: () => atoms,
  });
  const kept = result.messages.at(-1).source.knowledge;
  assert.ok(kept.length >= 1 && kept.length < 3, "the shared budget removes at least one atom but keeps one");
});

test("pre-step falls back to cosine order when the knowledge reranker fails", async () => {
  const atoms = [atom("k1", "first", 0.9), atom("k2", "second", 0.8), atom("k3", "third", 0.7)];
  const { result, calls } = await runPreStep({
    cfg: { knowledgeSeedK: 2 },
    search: async () => [],
    knowledge: () => atoms,
    reranker: { score: async () => { throw new Error("reranker unavailable"); } },
  });
  assert.deepEqual(result.messages.at(-1).source.knowledge, ["k1", "k2"]);
  assert.ok(calls.warnings.some((message) => /knowledge rerank skipped: reranker unavailable/.test(message)));
});

test("pre-step filters knowledge below knowledgeMinScore", async () => {
  const atoms = [atom("k1", "first", 0.9), atom("k2", "weak", 0.2), atom("k3", "third", 0.8)];
  const { result } = await runPreStep({
    cfg: { knowledgeSeedK: 5, knowledgeMinScore: 0.55 },
    search: async () => [],
    knowledge: () => atoms,
  });
  assert.deepEqual(result.messages.at(-1).source.knowledge, ["k1", "k3"]);
});
test("pre-step injects a startup block without review, scoring, or the inject budget", async () => {
  const startupAtoms = [atom("s1", "durable startup one"), atom("s2", "durable startup two")];
  const { result, calls } = await runPreStep({
    cfg: { startBlockK: 2, seedK: 0, knowledgeSeedK: 0, injectMaxChars: 1 },
    startup: () => startupAtoms,
  });
  assert.equal(calls.search.length, 0);
  assert.equal(calls.knowledge.length, 0);
  assert.equal(calls.review.length, 0);
  assert.deepEqual(calls.startup, [{ scopes: ["--home-yang-work--", "global"], limit: 2 }]);
  const injected = result.messages.at(-1);
  assert.deepEqual(injected.source.startBlock, ["s1", "s2"]);
  assert.equal(injected.source.turns.length, 0);
  assert.equal(injected.source.knowledge, undefined);
  const text = injected.content.map((b) => b.text).join("");
  assert.match(text, /^\[startup\] /);
  assert.ok(text.length > 1, "startup block is not charged to injectMaxChars");
});

test("knowledgeAutoInject=false suppresses both the startup block and reviewed knowledge", async () => {
  const startupAtoms = [atom("s1", "durable startup one")];
  const atoms = [atom("k1", "first durable atom")];
  const { result, calls } = await runPreStep({
    cfg: { startBlockK: 2, seedK: 0, knowledgeSeedK: 2, knowledgeAutoInject: false },
    startup: () => startupAtoms,
    knowledge: () => atoms,
  });
  assert.equal(calls.startup.length, 0);
  assert.equal(calls.knowledge.length, 0);
  assert.equal(result.messages.length, 1);
});

test("pre-step does not re-inject a startup block after the session is seeded", async () => {
  const startupAtoms = [atom("s1", "durable startup one")];
  const { result, calls } = await runPreStep({
    log: injectedLog({ turns: [40] }),
    cfg: { startBlockK: 2, perTurnK: 0, knowledgeSeedK: 0, knowledgeK: 0 },
    startup: () => startupAtoms,
  });
  assert.equal(calls.startup.length, 0);
  assert.equal(result.messages.length, 1);
});

test("a warm miss postpones the whole seed instead of emitting a startup-only block", async () => {
  const startupAtoms = [atom("s1", "durable startup one")];
  const hits = [turnHit(1, "seed passage about the vector index")];
  const atoms = [atom("k1", "durable seed atom")];
  const failed = await runPreStep({
    cfg: { startBlockK: 1, seedK: 1, knowledgeSeedK: 1 },
    startup: () => startupAtoms,
    search: async () => hits,
    knowledge: () => atoms,
    warm: async () => { throw new Error("models still loading"); },
  });
  assert.equal(failed.result.messages.length, 1, "nothing may be injected while the seed channels are not ready");
  assert.equal(failed.calls.startup.length, 0);
  assert.equal(failed.calls.search.length, 0);
  assert.equal(failed.calls.review.length, 0);

  const retried = await runPreStep({
    cfg: { startBlockK: 1, seedK: 1, knowledgeSeedK: 1 },
    startup: () => startupAtoms,
    search: async () => hits,
    knowledge: () => atoms,
  });
  const injected = retried.result.messages.at(-1);
  assert.deepEqual(injected.source.startBlock, ["s1"]);
  assert.deepEqual(injected.source.turns, [1]);
  assert.deepEqual(injected.source.knowledge, ["k1"]);
});

test("pre-step passes the captured model selection to the reviewer", async () => {
  const atoms = [atom("k1", "durable atom")];
  const { calls } = await runPreStep({
    cfg: { knowledgeSeedK: 1 },
    knowledge: () => atoms,
    modelSelection: { provider: "provider-x", model: "model-y" },
    reviewer: ({ candidates }) => candidates,
  });
  assert.deepEqual(calls.review[0].modelSelection, { provider: "provider-x", model: "model-y" });
});

test("a pending auto review retries through the auto channel even when knowledgeSeedK is zero", async () => {
  const atoms = [atom("k1", "first"), atom("k2", "second")];
  const { result, calls } = await runPreStep({
    log: injectedLog({ turns: [40], pending: true, pendingSource: "auto" }),
    cfg: { perTurnK: 0, knowledgeSeedK: 0, knowledgeK: 2 },
    knowledge: () => atoms,
    reviewer: ({ candidates }) => candidates,
  });
  assert.equal(calls.review.length, 1);
  assert.equal(calls.review[0].source, "auto");
  assert.deepEqual(result.messages.at(-1).source.knowledge, ["k1", "k2"]);
});

test("a seed block survives a startup read failure and records startupPending", async () => {
  const { result } = await runPreStep({
    cfg: { startBlockK: 1, seedK: 1, knowledgeSeedK: 0 },
    search: async () => [turnHit(1, "raw hit")],
    startup: () => { throw new Error("startup db down"); },
  });
  const injected = result.messages.at(-1);
  assert.deepEqual(injected.source.turns, [1]);
  assert.equal(injected.source.startupPending, true);
});

test("a failed startup read is marked pending and retried on a later turn", async () => {
  const startupAtoms = [atom("s1", "durable startup one")];
  const { result } = await runPreStep({
    log: injectedLog({ turns: [40], startupPending: true }),
    cfg: { startBlockK: 1, perTurnK: 0, knowledgeSeedK: 0, knowledgeK: 0 },
    startup: () => startupAtoms,
  });
  assert.deepEqual(result.messages.at(-1).source.startBlock, ["s1"]);
  assert.equal(result.messages.at(-1).source.startupPending, undefined);
});

test("a completed empty review is not re-run by the next turn even when no message can record knowledgeAt", async () => {
  let mode = "fail";
  const atoms = [atom("k1", "first")];
  const first = await runPreStep({
    log: injectedLog({ turns: [40], pending: true, pendingSource: "auto" }),
    cfg: { perTurnK: 0, knowledgeSeedK: 0, knowledgeK: 2, knowledgeEveryTurns: 2 },
    knowledge: () => atoms,
    reviewer: () => {
      if (mode === "fail") throw new Error("reviewer down");
      return [];
    },
  });
  assert.equal(first.calls.review.length, 1);
  assert.equal(first.result.messages.length, 1);

  mode = "empty";
  const second = await runPreStep({ fixture: first.fixture });
  assert.equal(second.calls.review.length, 2);
  assert.equal(second.result.messages.length, 1);

  const third = await runPreStep({ fixture: first.fixture });
  assert.equal(third.calls.review.length, 2, "the completed cycle must suppress another review");
  assert.equal(third.result.messages.length, 1);
});

test("a knowledge search failure leaves raw recall intact", async () => {
  const { result, calls } = await runPreStep({
    log: injectedLog({ turns: [40], pending: true, pendingSource: "auto" }),
    cfg: { perTurnK: 1, knowledgeSeedK: 0, knowledgeK: 2 },
    search: async () => [turnHit(1, "raw hit")],
    knowledge: () => { throw new Error("knowledge db unavailable"); },
  });
  assert.equal(calls.review.length, 0);
  const injected = result.messages.at(-1);
  assert.deepEqual(injected.source.turns, [1]);
  assert.equal(injected.source.knowledgePending, true);
});

test("pre-step injects only reviewer-approved knowledge and reports the review source", async () => {
  const atoms = [atom("k1", "first"), atom("k2", "second"), atom("k3", "third")];
  const { result, calls } = await runPreStep({
    cfg: { knowledgeSeedK: 3 },
    search: async () => [],
    knowledge: () => atoms,
    reviewer: ({ candidates }) => candidates.filter((item) => item.id === "k2"),
  });
  assert.equal(calls.review.length, 1);
  assert.equal(calls.review[0].source, "seed");
  assert.equal(calls.review[0].candidates.length, 3);
  assert.deepEqual(result.messages.at(-1).source.knowledge, ["k2"]);
  assert.equal(result.messages.at(-1).source.knowledgeAt, 1);
});

test("pre-step records likes only for atoms that survive the final budget", async () => {
  const atoms = [atom("k1", "first durable atom"), atom("k2", "second durable atom")];
  const { result, calls } = await runPreStep({
    cfg: { knowledgeSeedK: 2, injectMaxChars: 200 },
    search: async () => [],
    knowledge: () => atoms,
    reviewer: ({ candidates }) => candidates.map((item) => ({ ...item, reviewLabel: "relevant_useful" })),
  });
  assert.equal(result.messages.at(-1).source.knowledge.length, 1);
  assert.deepEqual(calls.likes, [{ ids: result.messages.at(-1).source.knowledge, source: "seed", sessionId: "sess-test" }]);
});

test("a failed knowledge review keeps raw recall and marks the source pending", async () => {
  const atoms = [atom("k1", "first"), atom("k2", "second")];
  const failed = await runPreStep({
    log: injectedLog({ turns: [40] }),
    cfg: { perTurnK: 1, knowledgeK: 2, knowledgeSeedK: 2 },
    search: async () => [turnHit(1, "raw hit")],
    knowledge: () => atoms,
    reviewer: () => { throw new Error("reviewer down"); },
  });
  const injected = failed.result.messages.at(-1);
  assert.deepEqual(injected.source.turns, [1]);
  assert.equal(injected.source.knowledgePending, true);
  assert.equal(injected.source.knowledgeAt, undefined);
  assert.equal(injected.source.knowledge, undefined);

  const retried = await runPreStep({
    log: [{ type: "user/message", seq: 1, data: { source: injected.source } }],
    cfg: { perTurnK: 1, knowledgeK: 2, knowledgeSeedK: 2 },
    search: async () => [],
    knowledge: () => atoms,
  });
  const after = retried.result.messages.at(-1);
  assert.deepEqual(after.source.knowledge, ["k1", "k2"]);
  assert.equal(after.source.knowledgeAt, 1);
  assert.equal(after.source.knowledgePending, undefined);
});

test("reviewed knowledge refreshes once every knowledgeEveryTurns human turns", async () => {
  const atoms = [atom("k1", "first")];
  const notDue = await runPreStep({
    log: [...injectedLog({ turns: [40], knowledge: ["k9"], knowledgeAt: 1 }), ...humanTurnLog(1)],
    cfg: { perTurnK: 0, knowledgeK: 2, knowledgeSeedK: 2, knowledgeEveryTurns: 2 },
    search: async () => [],
    knowledge: () => atoms,
  });
  assert.equal(notDue.calls.review.length, 0);
  assert.equal(notDue.result.messages.length, 1);

  const due = await runPreStep({
    log: [...injectedLog({ turns: [40], knowledge: ["k9"], knowledgeAt: 1 }), ...humanTurnLog(2)],
    cfg: { perTurnK: 0, knowledgeK: 2, knowledgeSeedK: 2, knowledgeEveryTurns: 2 },
    search: async () => [],
    knowledge: () => atoms,
  });
  assert.equal(due.calls.review.length, 1);
  assert.equal(due.calls.review[0].source, "auto");
  const injected = due.result.messages.at(-1);
  assert.deepEqual(injected.source.knowledge, ["k1"]);
  assert.equal(injected.source.knowledgeAt, 3);
});
