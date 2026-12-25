import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { openStore, getDistillCursor } from "../lib/store.mjs";
import { Config, normalizeConfig } from "../lib/config.mjs";
import { createPipeline, enqueueJob } from "../lib/v2/pipeline.mjs";
import { insertAtomNoTx } from "../lib/v2/knowledge.mjs";

function tempStore(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-pipe-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const db = openStore(path.join(dir, "memory.db"));
  t.after(() => { try { db.close(); } catch {} });
  return { dir, db };
}

function addTurn(db, seq, user = "Always use pnpm.", assistant = "Noted.") {
  const text = user + "\n\n" + assistant;
  return Number(db.prepare(
    "INSERT INTO turn (harness, session_id, turn_key, seq, project, cwd, ts, user_text, asst_text, text, chars, hash, state) VALUES ('dsh', 's1', ?, ?, NULL, NULL, ?, ?, ?, ?, ?, ?, 'active')",
  ).run("k" + seq, seq, 1000 + seq, user, assistant, text, text.length, "h" + seq).lastInsertRowid);
}

test("pipeline distills a window with one LLM call and marks the job done", async (t) => {
  const { db } = tempStore(t);
  for (let i = 1; i <= 5; i += 1) addTurn(db, i);
  const cfg = normalizeConfig(Config({
    designVersion: 2,
    distillProvider: "p",
    distillModel: "m",
    distillEveryTurns: 5,
    distillWindowMaxTurns: 12,
    distillTimeoutMs: 1000,
    pipelineMaxAttempts: 1,
    core: { maxItems: 0 },
  }));
  const calls = [];
  const llm = {
    async prepareCall() {
      return {
        config: {},
        async *stream() {
          calls.push(1);
          yield { type: "text-delta", index: 0, text: JSON.stringify({ facts: [{ text: "Always use pnpm.", kind: "preference" }] }) };
          yield { type: "finish", reason: { kind: "stop" } };
        },
      };
    },
  };
  const l0 = {
    ensureEmbedder: async () => ({ embed: async (texts) => texts.map(() => ({ vec: [1, 0] })) }),
  };
  const pipeline = createPipeline({ db, cfg, l0, llm, embedVer: "v" });
  t.after(() => pipeline.close());
  enqueueJob(db, { kind: "distill", harness: "dsh", sessionId: "s1" });
  await pipeline.tick();
  assert.equal(getDistillCursor(db, "s1"), 5);
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM knowledge").get().n, 1);
  assert.equal(db.prepare("SELECT status FROM pipeline_jobs WHERE kind = 'distill'").get().status, "done");
  assert.equal(calls.length, 1);
});

test("an auth error does not consume a turn", async (t) => {
  const { db } = tempStore(t);
  for (let i = 1; i <= 5; i += 1) addTurn(db, i);
  const cfg = normalizeConfig(Config({
    designVersion: 2,
    distillProvider: "p",
    distillModel: "m",
    distillEveryTurns: 5,
    distillTimeoutMs: 1000,
    pipelineMaxAttempts: 3,
    core: { maxItems: 0 },
  }));
  const llm = {
    async prepareCall() {
      return { config: {}, async *stream() { throw new Error("invalid api key"); } };
    },
  };
  const l0 = { ensureEmbedder: async () => ({ embed: async (texts) => texts.map(() => ({ vec: [1, 0] })) }) };
  const pipeline = createPipeline({ db, cfg, l0, llm, embedVer: "v" });
  t.after(() => pipeline.close());
  enqueueJob(db, { kind: "distill", harness: "dsh", sessionId: "s1" });
  await pipeline.tick();
  assert.equal(getDistillCursor(db, "s1"), 0);
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM knowledge").get().n, 0);
  const row = db.prepare("SELECT status, last_error FROM pipeline_jobs WHERE kind = 'distill'").get();
  assert.equal(row.status, "pending");
  assert.match(row.last_error, /invalid api key/);
});

test("a transient failure after max-token splits does not consume a turn", async (t) => {
  const { db } = tempStore(t);
  for (let i = 1; i <= 5; i += 1) addTurn(db, i);
  const cfg = normalizeConfig(Config({
    designVersion: 2,
    distillProvider: "p",
    distillModel: "m",
    distillEveryTurns: 5,
    distillWindowMaxTurns: 12,
    distillTimeoutMs: 1000,
    pipelineMaxAttempts: 3,
    core: { maxItems: 0 },
  }));
  let calls = 0;
  const llm = {
    async prepareCall() {
      calls += 1;
      const attempt = calls;
      return {
        config: {},
        async *stream() {
          if (attempt <= 2) {
            yield { type: "finish", reason: { kind: "max-tokens" } };
            return;
          }
          if (attempt === 3) throw new Error("socket hang up");
          yield { type: "text-delta", index: 0, text: JSON.stringify({ facts: [{ text: "Always use pnpm.", kind: "preference" }] }) };
          yield { type: "finish", reason: { kind: "stop" } };
        },
      };
    },
  };
  const l0 = {
    ensureEmbedder: async () => ({ embed: async (texts) => texts.map(() => ({ vec: [1, 0] })) }),
  };
  const pipeline = createPipeline({ db, cfg, l0, llm, embedVer: "v" });
  t.after(() => pipeline.close());
  enqueueJob(db, { kind: "distill", harness: "dsh", sessionId: "s1" });
  await pipeline.tick();
  assert.equal(calls, 3);
  const row = db.prepare("SELECT * FROM pipeline_jobs WHERE id = 1").get();
  assert.equal(row.llm_calls, 3);
  db.prepare("UPDATE pipeline_jobs SET status = 'running', lease_token = 'test', lease_until = ? WHERE id = 1").run(Date.now() + 60000);
  const result = await pipeline.runDistill({ ...row, status: "running", lease_token: "test" }, () => true);
  assert.equal(result.ok, false);
  assert.equal(result.retry, true);
  assert.equal(calls, 3);
  assert.equal(getDistillCursor(db, "s1"), 0);
});

test("a parse failure at the end of the call budget consumes one turn", async (t) => {
  const { db } = tempStore(t);
  for (let i = 1; i <= 5; i += 1) addTurn(db, i);
  const cfg = normalizeConfig(Config({
    designVersion: 2,
    distillProvider: "p",
    distillModel: "m",
    distillEveryTurns: 5,
    distillTimeoutMs: 1000,
    pipelineMaxAttempts: 3,
    core: { maxItems: 0 },
  }));
  const pipeline = createPipeline({ db, cfg, l0: { ensureEmbedder: async () => ({ embed: async () => [] }) }, llm: {}, embedVer: "v" });
  t.after(() => pipeline.close());
  enqueueJob(db, { kind: "distill", harness: "dsh", sessionId: "s1" });
  db.prepare("UPDATE pipeline_jobs SET status = 'running', lease_token = 'test', lease_until = ?, llm_calls = 3, last_error = 'DISTILL_PARSE: bad json' WHERE id = 1").run(Date.now() + 60000);
  const row = db.prepare("SELECT * FROM pipeline_jobs WHERE id = 1").get();
  const result = await pipeline.runDistill(row, () => true);
  assert.equal(result.consumed, true);
  assert.equal(getDistillCursor(db, "s1"), 1);
});


test("evidence core review does not require an LLM route", async (t) => {
  const { db } = tempStore(t);
  const turn = addTurn(db, 1);
  insertAtomNoTx(db, { text: "Always use pnpm.", sourceTurns: [turn], embedding: [1, 0], embedVer: "v", now: 1000 });
  const cfg = normalizeConfig(Config({
    designVersion: 2,
    core: { maxItems: 1, admission: "evidence" },
  }));
  const pipeline = createPipeline({ db, cfg, l0: null, llm: null, embedVer: "v" });
  t.after(() => pipeline.close());
  enqueueJob(db, { kind: "core" });
  await pipeline.tick();
  const job = db.prepare("SELECT status FROM pipeline_jobs WHERE kind = 'core'").get();
  assert.equal(job.status, "done");
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM knowledge WHERE core_rank IS NOT NULL").get().n, 1);
});
test("pipeline startup independently enqueues an evidence core review", async (t) => {
  const { db } = tempStore(t);
  const turn = addTurn(db, 1);
  insertAtomNoTx(db, { text: "Always use pnpm.", sourceTurns: [turn], embedding: [1, 0], embedVer: "v", now: 1000 });
  const cfg = normalizeConfig(Config({
    designVersion: 2,
    distill: { enabled: false },
    core: { maxItems: 1, admission: "evidence" },
  }));
  const pipeline = createPipeline({ db, cfg, l0: null, llm: null, embedVer: "v" });
  t.after(() => pipeline.close());
  pipeline.start();
  await pipeline.tick();
  const job = db.prepare("SELECT status FROM pipeline_jobs WHERE kind = 'core'").get();
  assert.equal(job.status, "done");
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM knowledge WHERE core_rank IS NOT NULL").get().n, 1);
});

test("a core job with core disabled completes without a route", async (t) => {
  const { db } = tempStore(t);
  const cfg = normalizeConfig(Config({
    designVersion: 2,
    distill: { enabled: false },
    core: { maxItems: 0 },
  }));
  const pipeline = createPipeline({ db, cfg, l0: null, llm: null, embedVer: "v" });
  t.after(() => pipeline.close());
  enqueueJob(db, { kind: "core" });
  await pipeline.tick();
  const job = db.prepare("SELECT status FROM pipeline_jobs WHERE kind = 'core'").get();
  assert.equal(job.status, "done");
});

test("a transient failure retires the running job when a pending sibling exists", async (t) => {
  const { db } = tempStore(t);
  for (let i = 1; i <= 5; i += 1) addTurn(db, i);
  const cfg = normalizeConfig(Config({
    designVersion: 2,
    distillProvider: "p",
    distillModel: "m",
    distillEveryTurns: 5,
    distillWindowMaxTurns: 12,
    distillTimeoutMs: 1000,
    pipelineMaxAttempts: 3,
    core: { maxItems: 0 },
  }));
  let calls = 0;
  const llm = {
    async prepareCall() {
      calls += 1;
      const attempt = calls;
      return {
        config: {},
        async *stream() {
          if (attempt === 1) {
            enqueueJob(db, { kind: "distill", harness: "dsh", sessionId: "s1" });
            throw new Error("socket hang up");
          }
          yield { type: "text-delta", index: 0, text: JSON.stringify({ facts: [{ text: "Always use pnpm.", kind: "preference" }] }) };
          yield { type: "finish", reason: { kind: "stop" } };
        },
      };
    },
  };
  const l0 = {
    ensureEmbedder: async () => ({ embed: async (texts) => texts.map(() => ({ vec: [1, 0] })) }),
  };
  const pipeline = createPipeline({ db, cfg, l0, llm, embedVer: "v" });
  t.after(() => pipeline.close());
  enqueueJob(db, { kind: "distill", harness: "dsh", sessionId: "s1" });
  await pipeline.tick();
  const rows = db.prepare("SELECT status FROM pipeline_jobs WHERE kind = 'distill' ORDER BY id").all();
  assert.deepEqual(rows.map((row) => row.status), ["done", "done"]);
  assert.equal(getDistillCursor(db, "s1"), 5);
  assert.equal(calls, 2);
});
