import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import vm from "node:vm";
import { openStore } from "../lib/store.mjs";

const HOUR = 3600_000;
const DAY = 24 * HOUR;

function tempStore(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-panel-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const db = openStore(path.join(dir, "memory.db"));
  t.after(() => { try { db.close(); } catch {} });
  return { dir, db };
}

function addTurn(db, {
  id = null,
  harness = "dsh",
  session = "sess-1",
  seq = 1,
  project = "p1",
  cwd = "/home/yang/work",
  ts = Date.now(),
  chars = 100,
  state = "active",
} = {}) {
  const info = db.prepare(
    "INSERT INTO turn (id, harness, session_id, turn_key, seq, project, cwd, ts, user_text, asst_text, text, chars, hash, state) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
  ).run(id, harness, session, "key-" + session + "-" + seq, seq, project, cwd, ts, "u", "a", "u\n\na", chars, "hash-" + harness + "-" + session + "-" + seq, state);
  return Number(info.lastInsertRowid);
}

function addChunk(db, turnId, { idx = 0, state = "indexed" } = {}) {
  db.prepare(
    "INSERT INTO chunk (turn_id, idx, char_start, char_end, ntok, text, vec_index, state) VALUES (?, ?, 0, 1, 1, 'chunk', 0, ?)",
  ).run(turnId, idx, state);
}

function addAtomRow(db, {
  id,
  text = id,
  kind = "fact",
  now = Date.now(),
  embedVer = "v1",
  embedding = true,
  coreRank = null,
  sourceTurns = [1],
  activeUntil = null,
  supersededBy = null,
} = {}) {
  const blob = embedding ? Buffer.from(new Float32Array([1, 0]).buffer) : null;
  db.prepare(
    "INSERT INTO knowledge (id, scope, text, context, type, importance, hash, source_turns, created_at, updated_at, embed_ver, embedding, kind, active_until, superseded_by, core_rank) VALUES (?, 'global', ?, NULL, ?, 2, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
  ).run(id, text, kind, "h-" + id, JSON.stringify(sourceTurns), now, now, embedding ? embedVer : null, blob, kind, activeUntil, supersededBy, coreRank);
  db.prepare(
    "INSERT INTO knowledge_audit (knowledge_id, op, old_text, new_text, detail, reason, model, ts) VALUES (?, 'add', NULL, ?, NULL, 'distill', 'm', ?)",
  ).run(id, text, now);
  return id;
}

function addJob(db, { kind = "distill", status = "pending", now = Date.now(), error = null } = {}) {
  db.prepare(
    "INSERT INTO pipeline_jobs (kind, harness, session_id, status, attempts, llm_calls, next_run_at, lease_until, lease_token, last_error, created_at, updated_at) VALUES (?, 'dsh', ?, ?, 0, 0, ?, NULL, NULL, ?, ?, ?)",
  ).run(kind, "job-session-" + Math.random(), status, now, error, now, now);
}

test("status summarizes L0/L1/L2, index coverage, pipeline and L2 content", async (t) => {
  const { db } = tempStore(t);
  const now = 1_800_000_000_000;
  const t1 = addTurn(db, { session: "s1", seq: 1, ts: now - 1000, chars: 120 });
  addTurn(db, { session: "s1", seq: 2, ts: now - 500, chars: 80 });
  addTurn(db, { session: "skipped", seq: 1, state: "skipped", ts: now - 400, chars: 50, harness: "pi" });
  addChunk(db, t1, { idx: 0, state: "indexed" });
  addChunk(db, t1, { idx: 1, state: "pending" });

  addAtomRow(db, { id: "core-1", text: "Always verify the build.", kind: "decision", now: now - 3000, coreRank: 1, sourceTurns: [1, 2] });
  addAtomRow(db, { id: "pending-embed", text: "Pending embedding atom.", kind: "fact", now: now - 2000, embedding: false });
  addAtomRow(db, { id: "expired", text: "Expired atom.", kind: "fact", now: now - 1500, activeUntil: now - 10 });
  addAtomRow(db, { id: "superseded", text: "Superseded atom.", kind: "fact", now: now - 1000, supersededBy: "core-1" });
  db.prepare("INSERT INTO distill_cursor (harness, session_id, last_seq, updated_at) VALUES ('dsh', 's1', 1, ?)").run(now);
  addJob(db, { kind: "distill", status: "pending", now: now - 100 });
  addJob(db, { kind: "maintenance", status: "done", now: now - 200 });

  const { buildStatus } = await import("../lib/panel.mjs");
  const status = buildStatus(db, { cfg: { coreMaxItems: 24, embedModel: "embed-x", rerankModel: "rerank-x" }, embedVer: "v1", now });

  assert.equal(status.layers.raw.turns, 2);
  assert.equal(status.layers.raw.sessions, 1);
  assert.equal(status.layers.raw.chars, 200);
  assert.deepEqual(status.index, { total: 2, indexed: 1, pendingChunks: 1, pendingTurns: 2, coverage: 0.5 });
  assert.equal(status.layers.knowledge.active, 2);
  assert.equal(status.layers.knowledge.core, 1);
  assert.equal(status.layers.knowledge.expired, 1);
  assert.equal(status.layers.knowledge.superseded, 1);
  assert.equal(status.layers.knowledge.missingEmbedding, 1);
  assert.equal(status.layers.knowledge.byKind.decision, 1);
  assert.equal(status.layers.knowledge.byKind.fact, 1);
  assert.equal(status.layers.core.maxItems, 24);
  assert.deepEqual(status.layers.core.items.map((item) => item.id), ["core-1"]);
  assert.equal(status.layers.core.items[0].text, "Always verify the build.");
  assert.equal(status.layers.core.items[0].rank, 1);
  assert.equal(status.pipeline.pending, 1);
  assert.equal(status.pipeline.running, 0);
  assert.equal(status.pipeline.failed, 0);
  assert.equal(status.pipeline.failedRecent, 0);
  assert.equal(status.pipeline.pendingDistill, 1);
  assert.ok(status.pipeline.lastSuccess >= now - 200);
  assert.deepEqual(status.sources.dsh, { turns: 2, sessions: 1 });
  assert.equal(status.health.level, "attention");
  assert.ok(status.health.issues.some((issue) => issue.code === "missing_embeddings" && issue.count === 1));
  assert.equal(status.layers.knowledge.recentAdded, 4);
  assert.equal(status.system.embedVer, "v1");
  assert.equal(status.system.embedModel, "embed-x");
});

test("recent knowledge additions use audit time and current lifecycle status", async (t) => {
  const { db } = tempStore(t);
  const now = 1_800_000_000_000;
  addAtomRow(db, { id: "k-active", text: "Active atom", kind: "preference", now: now - 1000, coreRank: 2, sourceTurns: [11, 12] });
  addAtomRow(db, { id: "k-pending", text: "Pending atom", kind: "fact", now: now - 2000, embedding: false });
  addAtomRow(db, { id: "k-superseded", text: "Replaced atom", kind: "fact", now: now - 3000, supersededBy: "k-active" });
  addAtomRow(db, { id: "k-expired", text: "Expired atom", kind: "fact", now: now - 4000, activeUntil: now - 1 });
  addAtomRow(db, { id: "k-deleted", text: "Deleted atom", kind: "fact", now: now - 5000 });
  db.prepare("DELETE FROM knowledge WHERE id = 'k-deleted'").run();
  addAtomRow(db, { id: "k-old", text: "Old atom", kind: "fact", now: now - 10 * DAY });
  addTurn(db, { session: "s1", seq: 1, ts: now - 500, chars: 10 });

  const { buildRecent } = await import("../lib/panel.mjs");
  const recent = buildRecent(db, { embedVer: "v1", days: 7, type: "knowledge", now });
  assert.deepEqual(recent.summary.knowledge, {
    added: 5,
    active: 1,
    pendingEmbed: 1,
    superseded: 1,
    expired: 1,
    deleted: 1,
  });
  const byId = new Map(recent.items.map((item) => [item.id, item]));
  assert.equal(byId.get("k-active").status, "active");
  assert.equal(byId.get("k-active").layer, "core");
  assert.equal(byId.get("k-active").coreRank, 2);
  assert.equal(byId.get("k-active").evidenceCount, 2);
  assert.equal(byId.get("k-active").ts, now - 1000);
  assert.equal(byId.get("k-pending").status, "pending_embed");
  assert.equal(byId.get("k-superseded").status, "superseded");
  assert.equal(byId.get("k-expired").status, "expired");
  assert.equal(byId.get("k-deleted").status, "deleted");
  assert.equal(byId.get("k-deleted").text, "Deleted atom");
  assert.equal(byId.has("k-old"), false);
  assert.equal(recent.type, "knowledge");
});

test("recent raw memories expose indexing and distillation status", async (t) => {
  const { db } = tempStore(t);
  const now = 1_800_000_000_000;
  const ready = addTurn(db, { session: "ready", seq: 1, ts: now - 600, chars: 10 });
  addChunk(db, ready, { state: "indexed" });
  db.prepare("INSERT INTO distill_cursor (harness, session_id, last_seq, updated_at) VALUES ('dsh', 'ready', 1, ?)").run(now);

  const pendingIndex = addTurn(db, { session: "pending-index", seq: 1, ts: now - 500, chars: 20 });
  addChunk(db, pendingIndex, { state: "pending" });

  const pendingDistill = addTurn(db, { session: "ready", seq: 2, ts: now - 400, chars: 30 });
  addChunk(db, pendingDistill, { state: "indexed" });

  addTurn(db, { session: "skipped", seq: 1, ts: now - 300, chars: 40, state: "skipped" });
  addTurn(db, { session: "rewound", seq: 1, ts: now - 200, chars: 50, state: "rewound" });
  addTurn(db, { session: "forgotten", seq: 1, ts: now - 100, chars: 60, state: "forgotten" });
  addTurn(db, { session: "old", seq: 1, ts: now - 9 * DAY, chars: 70 });

  const { buildRecent } = await import("../lib/panel.mjs");
  const recent = buildRecent(db, { days: 7, type: "raw", now });
  assert.deepEqual(recent.summary.raw, {
    added: 6,
    ready: 1,
    pendingIndex: 1,
    pendingDistill: 1,
    skipped: 1,
    rewound: 1,
    forgotten: 1,
  });
  const statuses = Object.fromEntries(recent.items.map((item) => [item.sessionId + ":" + item.chars, item.status]));
  assert.equal(statuses["ready:10"], "ready");
  assert.equal(statuses["pending-index:20"], "pending_index");
  assert.equal(statuses["ready:30"], "pending_distill");
  assert.equal(statuses["skipped:40"], "skipped");
  assert.equal(statuses["rewound:50"], "rewound");
  assert.equal(statuses["forgotten:60"], "forgotten");
  assert.equal(recent.items.length, 6);
});

function writeSession(dir, { id, cwd = "/home/yang/work", lines }) {
  const sessionDir = path.join(dir, "--home-yang-work--", id);
  fs.mkdirSync(sessionDir, { recursive: true });
  const file = path.join(sessionDir, "session.v4.jsonl.zstd");
  fs.writeFileSync(file, zlib.zstdCompressSync(Buffer.from(lines.map((line) => JSON.stringify(line)).join("\n") + "\n")));
  return file;
}

test("session usage reader counts visible memory injections and memory_search calls", async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-usage-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const now = 1_800_000_000_000;
  const memoryText = "<memory>\n<knowledge>\na\nb\n</knowledge>\n<history>\nx\ny\nz\n</history>\n</memory>";
  writeSession(dir, {
    id: "sess-usage",
    lines: [
      { type: "session", version: 4, id: "sess-usage", createdAt: now - 10 * DAY, cwd: "/home/yang/work" },
      { type: "user/message", seq: 1, time: now - 2 * DAY, data: { content: [{ type: "text", text: memoryText }], source: { kind: "memory", form: "recall", version: 2, seed: true, turns: [10, 11, 12], knowledge: ["k1", "k2"] } } },
      { type: "tool/ptc-dispatch", seq: 2, time: now - 2 * DAY + 1000, data: { name: "memory_search", subCallId: "p1", arguments: { query: "q" } } },
      { type: "user/message", seq: 3, time: now - DAY, data: { content: [{ type: "text", text: "hidden block" }], source: { kind: "memory", form: "recall", version: 2, turns: [99], knowledge: ["k9"] } } },
      { type: "user/message", seq: 4, time: now - DAY + 100, data: { content: [{ type: "text", text: "displaced" }] }, surfaceOp: { op: "replace", startSeq: 3, endSeq: 3 } },
      { type: "tool/call", seq: 5, time: now - DAY + 2000, data: { name: "memory_search", callId: "c1", arguments: "{}" } },
      { type: "tool/call", seq: 6, time: now - DAY + 3000, data: { name: "memory_search", callId: "c1", arguments: "{}" } },
      { type: "tool/call", seq: 7, time: now - DAY + 4000, data: { name: "read", callId: "c2" } },
      { type: "user/message", seq: 8, time: now - 20 * DAY, data: { content: [{ type: "text", text: "old" }], source: { kind: "user" } } },
    ],
  });
  const { createUsageReader } = await import("../lib/panel.mjs");
  const reader = createUsageReader({ sessionsDir: dir });
  const usage = reader.collect({ days: 7, now, timeZone: "Asia/Shanghai" });
  assert.equal(usage.available, true);
  assert.equal(usage.totals.sessions, 1);
  assert.equal(usage.totals.recalls, 1);
  assert.equal(usage.totals.searches, 2);
  assert.equal(usage.totals.l1, 2);
  assert.equal(usage.totals.l0, 3);
  assert.equal(usage.totals.recallItems, 5);
  assert.equal(usage.totals.recallChars, Array.from(memoryText).length);
  assert.equal(usage.trend.length, 7);
  assert.equal(usage.trend.reduce((sum, bucket) => sum + bucket.recalls, 0), 1);
  assert.equal(usage.trend.reduce((sum, bucket) => sum + bucket.searches, 0), 2);
  assert.equal(usage.sessions.length, 1);
  assert.equal(usage.sessions[0].sessionId, "sess-usage");
  assert.equal(usage.sessions[0].cwd, "/home/yang/work");
  assert.equal(usage.sessions[0].recalls, 1);
  assert.equal(usage.sessions[0].searches, 2);
  assert.equal(usage.sessions[0].l1, 2);
  assert.equal(usage.sessions[0].l0, 3);

  const filtered = reader.collect({ days: 7, now, search: "no-such-session" });
  assert.equal(filtered.sessions.length, 0);
  assert.equal(filtered.sessionsTotal, 0);
  assert.equal(filtered.totals.sessions, 1);
});

test("panel payload dispatches views and route returns read-only JSON", async (t) => {
  const { dir, db } = tempStore(t);
  const now = 1_800_000_000_000;
  addTurn(db, { session: "s1", seq: 1, ts: now - 1000 });
  const { panelPayload, registerPanelRoute, PANEL_PATH } = await import("../lib/panel.mjs");
  const payload = panelPayload(db, { query: new URLSearchParams("view=recent&type=raw&days=7"), cfg: {}, embedVer: "v", now });
  assert.equal(payload.view, "recent");
  assert.equal(payload.generatedAt, now);
  assert.equal(payload.recent.type, "raw");
  assert.equal(payload.recent.items.length, 1);

  let route = null;
  const fakeCtx = {
    inject(deps, callback) {
      assert.deepEqual(deps, ["webServer"]);
      callback({
        webServer: { register(registered) { route = registered; return () => {}; } },
        effect(fn) { return fn(); },
      });
    },
    effect(fn) { return fn(); },
  };
  registerPanelRoute(fakeCtx, { db, cfg: {}, embedVer: "v", sessionsDir: path.join(dir, "no-sessions") });
  assert.equal(route.kind, "exact");
  assert.equal(route.path, PANEL_PATH);
  assert.equal(typeof route.resource, "function");
  const response = await route.resource(new Request("http://localhost" + PANEL_PATH + "?view=status"));
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type"), /application\/json/);
  const body = await response.json();
  assert.equal(body.view, "status");
  assert.ok(body.status);
});

test("client bundle registers the global Memory panel and sidebar entry", () => {
  const source = fs.readFileSync(new URL("../lib/client.js", import.meta.url), "utf8");
  let spec = null;
  const React = { createElement: () => null };
  const window = { __ModuleLoader__: { load(input) { spec = input; } } };
  vm.runInNewContext(source, { window, console });
  assert.ok(spec, "client bundle must call window.__ModuleLoader__.load");
  assert.equal(spec.id, "rag-mem");
  const plugin = spec.factory((name) => {
    if (name === "react") return React;
    throw new Error("unexpected require: " + name);
  });
  const registrations = [];
  const ctx = {
    slots: {
      inject(name, factory) {
        const off = factory();
        return off;
      },
      register(options, component) {
        registrations.push({ options, component });
        return () => {};
      },
    },
  };
  plugin.apply(ctx);
  const main = registrations.find((entry) => entry.options.name === "main");
  const row = registrations.find((entry) => entry.options.name === "sidebar.panellist");
  assert.ok(main, "main panel registration missing");
  assert.equal(main.options.key, "rag-mem");
  assert.ok(row, "sidebar.panellist registration missing");
  assert.equal(row.options.id, "rag-mem");
  assert.equal(typeof main.component, "function");
  assert.equal(typeof row.component, "function");
});
