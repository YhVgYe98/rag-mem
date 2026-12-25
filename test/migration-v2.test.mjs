import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { openStore } from "../lib/store.mjs";
import { insertKnowledge, listKnowledge, knowledgeHash } from "../lib/knowledge.mjs";
import { insertAtomNoTx, searchL1 } from "../lib/v2/knowledge.mjs";

function legacyStore(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-migrate-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const dbPath = path.join(dir, "memory.db");
  const db = new DatabaseSync(dbPath);
  db.exec(`
    CREATE TABLE knowledge (
      id TEXT PRIMARY KEY, scope TEXT NOT NULL, text TEXT NOT NULL, context TEXT, type TEXT NOT NULL,
      importance INTEGER NOT NULL, hash TEXT NOT NULL, source_turns TEXT NOT NULL,
      created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL, embed_ver TEXT, embedding BLOB
    );
    CREATE TABLE knowledge_audit (
      id INTEGER PRIMARY KEY, knowledge_id TEXT NOT NULL, op TEXT NOT NULL, old_text TEXT, new_text TEXT,
      reason TEXT, model TEXT, ts INTEGER NOT NULL
    );
    CREATE TABLE distill_cursor (session_id TEXT PRIMARY KEY, last_seq INTEGER NOT NULL, updated_at INTEGER NOT NULL);
  `);
  const insert = db.prepare("INSERT INTO knowledge (id, scope, text, context, type, importance, hash, source_turns, created_at, updated_at, embed_ver, embedding) VALUES (?, ?, ?, NULL, 'fact', 2, ?, '[]', 1, 2, 'v1', ?)");
  const vector = Buffer.from(new Float32Array([1, 0, 0, 0]).buffer);
  insert.run("k1", "--p--", "x".repeat(160) + "A", "old1", vector);
  insert.run("k2", "--q--", "x".repeat(160) + "B", "old2", vector);
  db.prepare("INSERT INTO distill_cursor (session_id, last_seq, updated_at) VALUES ('s1', 4, 1)").run();
  db.close();
  const store = openStore(dbPath);
  t.after(() => { try { store.close(); } catch {} });
  return { store, dbPath };
}

test("v2 migration preserves distinct long atoms and invalidates their vectors", (t) => {
  const { store } = legacyStore(t);
  const rows = store.prepare("SELECT id, text, embed_ver, embedding FROM knowledge ORDER BY id").all();
  assert.equal(rows.length, 2);
  assert.equal(rows[0].text.endsWith("…"), true);
  assert.equal(rows[1].text.endsWith("…"), true);
  assert.equal(Array.from(rows[0].text).length, 160);
  assert.equal(rows[0].embed_ver, null);
  assert.equal(rows[0].embedding, null);
  const oldTexts = store.prepare("SELECT old_text FROM knowledge_audit WHERE op = 'migrate' ORDER BY id").all().map((row) => row.old_text);
  assert.deepEqual(oldTexts.map((text) => text.at(-1)), ["A", "B"]);
});

test("v2 migration preserves lifecycle fields when repairing a unique-hash draft", (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-fields-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const dbPath = path.join(dir, "memory.db");
  let db = openStore(dbPath);
  const active = insertAtomNoTx(db, { text: "retired atom", embedding: [1, 0], embedVer: "v", now: 1000 });
  const replacement = insertAtomNoTx(db, { text: "replacement atom", embedding: [0, 1], embedVer: "v", now: 1000 });
  db.prepare("UPDATE knowledge SET kind = 'lesson', active_until = 1000, superseded_by = ?, core_rank = 2 WHERE id = ?").run(replacement, active);
  db.exec("CREATE UNIQUE INDEX knowledge_hash_unique ON knowledge(hash)");
  db.close();
  db = openStore(dbPath);
  t.after(() => { try { db.close(); } catch {} });
  const row = db.prepare("SELECT kind, active_until, superseded_by, core_rank FROM knowledge WHERE id = ?").get(active);
  assert.deepEqual({ ...row }, { kind: "lesson", active_until: 1000, superseded_by: replacement, core_rank: 2 });
  assert.equal(searchL1(db, { queryVec: [1, 0], embedVer: "v", limit: 10, coreMaxItems: 24, now: 2000 }).some((atom) => atom.id === active), false);
});

test("v2 migration merges duplicate hashes without optional like/review tables", (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-no-refs-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const dbPath = path.join(dir, "memory.db");
  const old = new DatabaseSync(dbPath);
  old.exec(`
    CREATE TABLE knowledge (
      id TEXT PRIMARY KEY, scope TEXT NOT NULL, text TEXT NOT NULL, context TEXT, type TEXT NOT NULL,
      importance INTEGER NOT NULL, hash TEXT NOT NULL, source_turns TEXT NOT NULL,
      created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL, embed_ver TEXT, embedding BLOB
    );
    CREATE TABLE knowledge_audit (
      id INTEGER PRIMARY KEY, knowledge_id TEXT NOT NULL, op TEXT NOT NULL, old_text TEXT, new_text TEXT,
      reason TEXT, model TEXT, ts INTEGER NOT NULL
    );
    CREATE TABLE distill_cursor (session_id TEXT PRIMARY KEY, last_seq INTEGER NOT NULL, updated_at INTEGER NOT NULL);
  `);
  const insert = old.prepare("INSERT INTO knowledge (id, scope, text, context, type, importance, hash, source_turns, created_at, updated_at, embed_ver, embedding) VALUES (?, ?, 'duplicate body', NULL, 'fact', 2, 'old-hash', '[]', 1, 2, NULL, NULL)");
  insert.run("k1", "--a--");
  insert.run("k2", "--b--");
  old.close();
  const store = openStore(dbPath);
  t.after(() => { try { store.close(); } catch {} });
  assert.equal(store.prepare("SELECT COUNT(*) AS n FROM knowledge").get().n, 1);
});

test("v2 migration rebuilds an intermediate cursor table that has harness but the old key", (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-cursor-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const dbPath = path.join(dir, "memory.db");
  const old = new DatabaseSync(dbPath);
  old.exec("CREATE TABLE distill_cursor (session_id TEXT PRIMARY KEY, last_seq INTEGER NOT NULL, updated_at INTEGER NOT NULL, harness TEXT)");
  old.prepare("INSERT INTO distill_cursor (session_id, last_seq, updated_at, harness) VALUES ('s1', 4, 1, 'dsh')").run();
  old.close();
  const store = openStore(dbPath);
  t.after(() => { try { store.close(); } catch {} });
  const info = store.prepare("PRAGMA table_info(distill_cursor)").all();
  assert.deepEqual(info.map((row) => row.name), ["harness", "session_id", "last_seq", "updated_at"]);
  assert.equal(store.prepare("SELECT last_seq FROM distill_cursor WHERE harness = 'dsh' AND session_id = 's1'").get().last_seq, 4);
  assert.doesNotThrow(() => store.prepare("INSERT INTO distill_cursor (harness, session_id, last_seq, updated_at) VALUES ('dsh', 's2', 1, 1) ON CONFLICT(harness, session_id) DO UPDATE SET last_seq = excluded.last_seq").run());
});

test("v2 migration rebuilds an intermediate cursor table and unifies the hash space", (t) => {
  const { store } = legacyStore(t);
  const cols = store.prepare("PRAGMA table_info(distill_cursor)").all().map((row) => row.name);
  assert.deepEqual(cols, ["harness", "session_id", "last_seq", "updated_at"]);
  assert.equal(store.prepare("SELECT harness FROM distill_cursor").get().harness, "dsh");
  const first = insertKnowledge(store, { scope: "--p--", text: "同一句话", type: "fact" });
  const second = insertKnowledge(store, { scope: "--q--", text: "同一句话", type: "fact" });
  assert.equal(first.inserted, true);
  assert.equal(second.inserted, false);
  assert.equal(second.existing.id, first.id);
  assert.equal(listKnowledge(store).length, 3);
  assert.ok(store.prepare("SELECT id FROM knowledge WHERE hash = ?").get(knowledgeHash("--p--", "同一句话")));
});
