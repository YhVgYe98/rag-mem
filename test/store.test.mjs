import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import {
  chunksPending,
  countTurnsAfter,
  earliestTurnsAfter,
  getDistillCursor,
  getMeta,
  insertChunks,
  latestTurnsAfter,
  markTurnsForgotten,
  markTurnsRewound,
  maxReferencedRows,
  maxVecIndex,
  openStore,
  putTurn,
  sha1,
  setChunkVectors,
  setDistillCursor,
  stats,
  turnIdOf,
  turnMetaByIds,
} from "../lib/store.mjs";

// The store owns the SQLite side of the memory. These tests run against a fresh
// temporary database: the schema is created by openStore itself, so nothing here
// touches ~/.dsh/storages/memory.

function makeStore(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-store-"));
  const dbPath = path.join(dir, "memory.db");
  const db = openStore(dbPath);
  t.after(() => {
    try {
      db.close();
    } catch {}
    fs.rmSync(dir, { recursive: true, force: true });
  });
  return { dir, dbPath, db };
}

function addTurn(db, key, { session = "s1", harness = "dsh", seq = 1, user = "u", asst = "a" } = {}) {
  putTurn(db, { harness, session_id: session, turn_key: key, seq, ts: 1, project: "p", cwd: "/tmp", user_text: user, asst_text: asst, text: user + "\n\n" + asst });
  return turnIdOf(db, harness, session, key);
}

function addChunks(db, turnId, texts) {
  insertChunks(db, turnId, texts.map((text, i) => ({ idx: i, char_start: 0, char_end: text.length, ntok: 4, text })));
  return db.prepare("SELECT id FROM chunk WHERE turn_id = ? ORDER BY idx").all(turnId).map((r) => Number(r.id));
}

// Rebuild the database the way a pre-0.3.1 release left it: no active-only
// index, optionally the full unique hash index that also rejected history
// copies. The raw connection is for seeding rows such an older release (and
// the old dedupe script) could have produced.
function openLegacyStore(t, { uniqueHashIndex = false } = {}) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-legacy-"));
  const dbPath = path.join(dir, "memory.db");
  const created = openStore(dbPath);
  created.close();
  const db = new DatabaseSync(dbPath);
  db.exec("DROP INDEX IF EXISTS turn_hash_active");
  db.exec("DROP INDEX IF EXISTS turn_hash_unique");
  if (uniqueHashIndex) db.exec("CREATE UNIQUE INDEX turn_hash_unique ON turn(hash)");
  t.after(() => {
    try {
      db.close();
    } catch {}
    fs.rmSync(dir, { recursive: true, force: true });
  });
  return { dir, dbPath, db };
}

function insertTurnRow(db, key, text, { state = "active", seq = 1, session = "s1" } = {}) {
  db.prepare(
    "INSERT INTO turn (harness, session_id, turn_key, seq, project, cwd, ts, user_text, asst_text, text, chars, hash, state) VALUES ('dsh', ?, ?, ?, NULL, NULL, 1, '', '', ?, ?, ?, ?)",
  ).run(session, key, seq, text, text.length, sha1(text), state);
  return sha1(text);
}

test("openStore creates the schema and applies a busy timeout", (t) => {
  const { dbPath, db } = makeStore(t);
  const tables = db.prepare("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name").all().map((r) => r.name);
  assert.deepEqual(tables, ["chunk", "distill_cursor", "knowledge", "knowledge_audit", "knowledge_like", "knowledge_review", "meta", "pipeline_jobs", "turn"]);
  assert.ok(db.prepare("PRAGMA table_info(knowledge)").all().some((column) => column.name === "context"));
  // Default node:sqlite timeout is 0: a concurrent writer fails instantly.
  assert.equal(db.prepare("PRAGMA busy_timeout").get().timeout, 5000);
  // Opening the same file again is idempotent (CREATE ... IF NOT EXISTS).
  const again = openStore(dbPath);
  assert.equal(again.prepare("PRAGMA busy_timeout").get().timeout, 5000);
  again.close();
});

test("putTurn is idempotent on (harness, session_id, turn_key)", (t) => {
  const { db } = makeStore(t);
  const turnId = addTurn(db, "m1");
  addTurn(db, "m1", { user: "changed" });
  assert.equal(stats(db).turns, 1);
  assert.equal(turnIdOf(db, "dsh", "s1", "m1"), turnId);
  assert.equal(turnIdOf(db, "dsh", "s2", "m1"), null);
});

test("putTurn skips exact duplicate text across sessions", (t) => {
  const { db } = makeStore(t);
  const first = putTurn(db, { harness: "dsh", session_id: "s1", turn_key: "m1", seq: 1, text: "same\n\nreply" });
  const second = putTurn(db, { harness: "dsh", session_id: "s2", turn_key: "m2", seq: 1, text: "same\n\nreply" });
  assert.equal(first, 1);
  assert.equal(second, 0);
  assert.equal(stats(db).turns, 1);
  assert.equal(turnIdOf(db, "dsh", "s1", "m1") !== null, true);
  assert.equal(turnIdOf(db, "dsh", "s2", "m2"), null);
});

test("turnMetaByIds returns the injection columns for every id across IN batches", (t) => {
  const { db } = makeStore(t);
  const ids = [];
  for (let i = 0; i < 1001; i++) ids.push(addTurn(db, "m" + i, { user: "user" + i, asst: "asst" }));
  const meta = turnMetaByIds(db, ids);
  assert.equal(meta.size, 1001);
  for (const id of [ids[0], ids[499], ids[500], ids[999], ids[1000]]) {
    const row = meta.get(id);
    const i = Number(row.turn_key.slice(1));
    assert.equal(row.id, id);
    assert.equal(row.harness, "dsh");
    assert.equal(row.session_id, "s1");
    assert.equal(row.turn_key, "m" + i);
    assert.equal(row.user_chars, ("user" + i).length);
    assert.equal(row.asst_chars, "asst".length);
    assert.equal(row.text, "user" + i + "\n\nasst");
    assert.equal(typeof row.text, "string");
  }
  // Duplicate and unknown ids are handled the same way as the single-row version.
  const part = turnMetaByIds(db, [ids[0], ids[0], 99999, String(ids[1])]);
  assert.equal(part.size, 2);
  assert.equal(turnMetaByIds(db, []).size, 0);
});

test("insertChunks writes every window of a turn in one transaction", (t) => {
  const { db } = makeStore(t);
  const turnId = addTurn(db, "m1");
  const chunkIds = addChunks(db, turnId, ["a", "b", "c"]);
  assert.equal(chunkIds.length, 3);
  assert.equal(chunksPending(db).length, 3);
  // An error on any window must roll the whole turn back, never leave a
  // half-indexed turn. (A Symbol cannot be bound, unlike NULL, which
  // INSERT OR IGNORE would silently skip.)
  assert.throws(
    () =>
      insertChunks(db, turnId, [
        { idx: 9, char_start: 0, char_end: 1, ntok: 1, text: "ok" },
        { idx: 10, char_start: 0, char_end: 1, ntok: 1, text: Symbol("bad") },
      ]),
    /bound to SQLite/,
  );
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM chunk WHERE turn_id = ? AND idx = 9").get(turnId).n, 0);
  assert.equal(stats(db).chunks, 3);
});

test("setChunkVectors names the vector rows and writes embed meta atomically", (t) => {
  const { db } = makeStore(t);
  const turnId = addTurn(db, "m1");
  const [a, b] = addChunks(db, turnId, ["a", "b"]);
  const changes = setChunkVectors(db, "model-v1", [{ id: a, vec_index: 0 }, { id: b, vec_index: 1 }], 2, 4);
  assert.equal(changes, 2);
  const rows = db.prepare("SELECT id, vec_index, state FROM chunk ORDER BY id").all();
  assert.deepEqual(rows.map((r) => [r.vec_index, r.state]), [[0, "indexed"], [1, "indexed"]]);
  assert.equal(getMeta(db, "embed_ver"), "model-v1");
  assert.equal(getMeta(db, "vec_count"), "2");
  assert.equal(getMeta(db, "vec_dim"), "4");
  assert.ok(Number(getMeta(db, "index_gen")) >= 1);
  assert.equal(maxVecIndex(db), 1);
  assert.equal(maxReferencedRows(db), 2);
});

test("setChunkVectors rejects an out-of-range vec_count before touching rows", (t) => {
  const { db } = makeStore(t);
  const turnId = addTurn(db, "m1");
  const [a] = addChunks(db, turnId, ["a"]);
  assert.throws(() => setChunkVectors(db, "v", [{ id: a, vec_index: 0 }], -1, 4), /vecCount/);
  assert.throws(() => setChunkVectors(db, "v", [{ id: a, vec_index: 0 }], 1, 0), /vecDim/);
  assert.equal(getMeta(db, "embed_ver"), null);
  assert.equal(db.prepare("SELECT state FROM chunk WHERE id = ?").get(a).state, "pending");
});

test("setChunkVectors rolls back chunk rows when the update fails", (t) => {
  const { db } = makeStore(t);
  const turnId = addTurn(db, "m1");
  const [a, b] = addChunks(db, turnId, ["a", "b"]);
  // The second UPDATE throws after the first one succeeded (a Symbol cannot be
  // bound), so the transaction must undo both chunk rows.
  assert.throws(() => setChunkVectors(db, "v", [{ id: a, vec_index: 0 }, { id: Symbol("bad"), vec_index: 1 }], 2, 4), /bound to SQLite/);
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM chunk WHERE state = 'indexed'").get().n, 0);
  assert.equal(getMeta(db, "embed_ver"), null);
});

test("markTurnsRewound marks turn and chunk rows and is idempotent", (t) => {
  const { db } = makeStore(t);
  const t1 = addTurn(db, "m1", { seq: 1 });
  const t2 = addTurn(db, "m2", { seq: 2, user: "u2", asst: "a2" });
  addChunks(db, t1, ["a1", "a2"]);
  addChunks(db, t2, ["b1"]);
  assert.equal(markTurnsRewound(db, "dsh", "s1", ["m1"]), 3); // one turn + two chunks
  assert.equal(db.prepare("SELECT state FROM turn WHERE id = ?").get(t1).state, "rewound");
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM chunk WHERE turn_id = ? AND state = 'rewound'").get(t1).n, 2);
  assert.equal(db.prepare("SELECT state FROM turn WHERE id = ?").get(t2).state, "active");
  // Retracted turns keep their rows but must no longer be recallable.
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM chunk c JOIN turn t ON t.id = c.turn_id WHERE t.state = 'active' AND c.state = 'indexed'").get().n, 0);
  assert.equal(markTurnsRewound(db, "dsh", "s1", ["m1"]), 0);
  assert.equal(markTurnsRewound(db, "dsh", "s2", ["m1"]), 0);
  assert.equal(markTurnsRewound(db, "dsh", "s1", []), 0);
});

test("markTurnsForgotten deletes chunks and keeps the turn text", (t) => {
  const { db } = makeStore(t);
  const turnId = addTurn(db, "m1", { user: "keep this user", asst: "and this reply" });
  addChunks(db, turnId, ["a", "b"]);
  const before = db.prepare("SELECT text FROM turn WHERE id = ?").get(turnId).text;
  assert.equal(markTurnsForgotten(db, [turnId]), 3); // one turn + two chunks
  const row = db.prepare("SELECT state, text FROM turn WHERE id = ?").get(turnId);
  assert.equal(row.state, "forgotten");
  assert.equal(row.text, before);
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM chunk WHERE turn_id = ?").get(turnId).n, 0);
  assert.equal(markTurnsForgotten(db, [turnId]), 0);
  assert.equal(markTurnsForgotten(db, [99999]), 0);
});

test("maxVecIndex / maxReferencedRows describe the indexed extent", (t) => {
  const { db } = makeStore(t);
  assert.equal(maxVecIndex(db), -1);
  assert.equal(maxReferencedRows(db), 0);
  const turnId = addTurn(db, "m1");
  const [a, b] = addChunks(db, turnId, ["a", "b"]);
  setChunkVectors(db, "v", [{ id: a, vec_index: 3 }, { id: b, vec_index: 7 }], 8, 4);
  assert.equal(maxVecIndex(db), 7);
  assert.equal(maxReferencedRows(db), 8);
});

test("distillation cursor counts pending turns and only moves forward", (t) => {
  const { db } = makeStore(t);
  addTurn(db, "a", { seq: 1, user: "u1", asst: "a1" });
  addTurn(db, "b", { seq: 2, user: "u2", asst: "a2" });
  addTurn(db, "c", { seq: 3, user: "u3", asst: "a3" });
  addTurn(db, "other", { seq: 9, session: "s2", user: "u9", asst: "a9" });
  assert.equal(countTurnsAfter(db, { sessionId: "s1" }), 3);
  assert.equal(countTurnsAfter(db, { sessionId: "s1", afterSeq: 1 }), 2);
  assert.equal(countTurnsAfter(db, { sessionId: "s2" }), 1);
  assert.deepEqual(latestTurnsAfter(db, { sessionId: "s1", limit: 2 }).map((row) => row.seq), [2, 3]);
  assert.equal(getDistillCursor(db, "s1"), 0);
  setDistillCursor(db, "s1", 3);
  assert.equal(getDistillCursor(db, "s1"), 3);
  // A retried older run must not rewind progress.
  setDistillCursor(db, "s1", 1);
  assert.equal(getDistillCursor(db, "s1"), 3);
});

test("earliestTurnsAfter returns the oldest window after a cursor with the same filters", (t) => {
  const { db } = makeStore(t);
  addTurn(db, "a", { seq: 1, user: "u1", asst: "a1" });
  addTurn(db, "b", { seq: 2, user: "u2", asst: "a2" });
  addTurn(db, "c", { seq: 3, user: "u3", asst: "a3" });
  addTurn(db, "other", { seq: 9, session: "s2", user: "u9", asst: "a9" });
  addTurn(db, "pi", { seq: 4, harness: "pi", user: "u4", asst: "a4" });
  assert.deepEqual(earliestTurnsAfter(db, { sessionId: "s1" }).map((row) => row.seq), [1, 2, 3]);
  assert.deepEqual(earliestTurnsAfter(db, { sessionId: "s1", limit: 2 }).map((row) => row.seq), [1, 2]);
  assert.deepEqual(earliestTurnsAfter(db, { sessionId: "s1", afterSeq: 1 }).map((row) => row.seq), [2, 3]);
  assert.deepEqual(earliestTurnsAfter(db, { sessionId: "s2" }).map((row) => row.seq), [9]);
  assert.deepEqual(earliestTurnsAfter(db, { sessionId: "s1", harness: "pi" }).map((row) => row.seq), [4]);
  // A rewound turn is history: the distillation window only walks active rows.
  markTurnsRewound(db, "dsh", "s1", ["a"]);
  assert.deepEqual(earliestTurnsAfter(db, { sessionId: "s1" }).map((row) => row.seq), [2, 3]);
});

test("putTurn stores a re-asked question after a rewind as a new active row", (t) => {
  const { db } = makeStore(t);
  const text = "same question\n\nsame answer";
  const oldId = addTurn(db, "m1", { seq: 1, user: "same question", asst: "same answer" });
  assert.equal(markTurnsRewound(db, "dsh", "s1", ["m1"]), 1);
  // dsh rewind keeps the old row and the user re-asks the same question with a
  // new message id. The new branch must be captured, the ancient one stays as
  // history rather than being un-rewound or silently dropped.
  const inserted = putTurn(db, { harness: "dsh", session_id: "s1", turn_key: "m2", seq: 2, ts: 2, text });
  assert.equal(inserted, 1);
  const rows = db.prepare("SELECT id, turn_key, state, hash FROM turn ORDER BY id").all();
  assert.equal(rows.length, 2);
  assert.deepEqual(rows.map((row) => row.state), ["rewound", "active"]);
  assert.equal(rows[0].id, oldId);
  assert.equal(rows[1].turn_key, "m2");
  assert.equal(rows[0].hash, rows[1].hash);
  // Only one active row per hash: a second active copy is still refused.
  assert.equal(putTurn(db, { harness: "dsh", session_id: "s1", turn_key: "m3", seq: 3, text }), 0);
  assert.equal(stats(db).turns, 2);
});

test("rewound and active rows with the same hash coexist", (t) => {
  const { db } = makeStore(t);
  const text = "again\n\nreply";
  addTurn(db, "m1", { seq: 1, user: "again", asst: "reply" });
  assert.equal(markTurnsRewound(db, "dsh", "s1", ["m1"]), 1);
  addTurn(db, "m2", { seq: 2, user: "again", asst: "reply" });
  assert.equal(markTurnsRewound(db, "dsh", "s1", ["m2"]), 1);
  const newId = addTurn(db, "m3", { seq: 3, user: "again", asst: "reply" });
  const rows = db.prepare("SELECT id, hash, state FROM turn ORDER BY id").all();
  assert.equal(rows.length, 3);
  assert.deepEqual(rows.map((row) => row.state), ["rewound", "rewound", "active"]);
  assert.equal(new Set(rows.map((row) => row.hash)).size, 1);
  assert.equal(rows[2].id, newId);
});

test("openStore migrates the legacy full-hash unique index to the active-only one", (t) => {
  const { dbPath, db: seed } = openLegacyStore(t, { uniqueHashIndex: true });
  const text = "legacy\n\nrow";
  insertTurnRow(seed, "m1", text);
  seed.close();

  const db = openStore(dbPath);
  t.after(() => db.close());
  const indexes = db.prepare("SELECT name, sql FROM sqlite_master WHERE type = 'index' AND tbl_name = 'turn'").all();
  assert.equal(indexes.some((index) => index.name === "turn_hash_unique"), false);
  const partial = indexes.find((index) => index.name === "turn_hash_active");
  assert.ok(partial, "active-only hash index installed");
  assert.match(partial.sql, /WHERE\s+state\s*=\s*'active'/i);
  // The migrated index keeps history copies insertable and still rejects a
  // second active row of the same text.
  insertTurnRow(db, "m2", text, { state: "rewound", seq: 2 });
  assert.throws(() => insertTurnRow(db, "m3", text, { seq: 3 }), /UNIQUE constraint failed/);
});

test("openStore tolerates a legacy database with duplicate active hashes", (t) => {
  const { dbPath, db: seed } = openLegacyStore(t);
  const text = "old duplicate\n\ntext";
  insertTurnRow(seed, "m1", text);
  insertTurnRow(seed, "m2", text);
  seed.close();

  // Failing plugin startup on data the one-time dedupe has not cleaned yet is
  // worse than running without the index; putTurn's own active check still
  // dedupes in the meantime.
  const db = openStore(dbPath);
  const names = db.prepare("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'turn'").all().map((index) => index.name);
  assert.equal(names.includes("turn_hash_unique"), false);
  assert.equal(names.includes("turn_hash_active"), false, "cleaning up the old rows is left to the dedupe script");
  assert.equal(putTurn(db, { harness: "dsh", session_id: "s1", turn_key: "m3", seq: 3, text }), 0);
  assert.equal(stats(db).turns, 2);
  // Once the extra active rows are gone (scripts/dedupe_turns.mjs --apply does
  // this), the next open installs the durable index itself.
  db.prepare("DELETE FROM turn WHERE turn_key = 'm2'").run();
  db.close();
  const reopened = openStore(dbPath);
  t.after(() => reopened.close());
  const partial = reopened.prepare("SELECT sql FROM sqlite_master WHERE type = 'index' AND name = 'turn_hash_active'").get();
  assert.ok(partial);
  assert.match(partial.sql, /WHERE\s+state\s*=\s*'active'/i);
});

test("openStore reports duplicate active hashes through the optional warn callback", (t) => {
  const { dbPath, db: seed } = openLegacyStore(t);
  const first = "old duplicate\n\ntext";
  const second = "another duplicate\n\ntext";
  insertTurnRow(seed, "m1", first);
  insertTurnRow(seed, "m2", first, { seq: 2 });
  insertTurnRow(seed, "m3", second, { seq: 3 });
  insertTurnRow(seed, "m4", second, { seq: 4 });
  seed.close();

  const warnings = [];
  const db = openStore(dbPath, { warn: (message) => warnings.push(message) });
  t.after(() => db.close());
  // Two duplicate groups, one report: an operator has to know the durable guard
  // is missing, not how many bad rows there are.
  assert.equal(warnings.length, 1);
  assert.match(warnings[0], /唯一索引未建立/);
  assert.match(warnings[0], /scripts\/dedupe_turns\.mjs/);
  // Reporting must not turn startup into a failure nor change index behaviour.
  const names = db.prepare("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'turn'").all().map((index) => index.name);
  assert.equal(names.includes("turn_hash_active"), false);
  assert.equal(putTurn(db, { harness: "dsh", session_id: "s1", turn_key: "m5", seq: 5, text: first }), 0);
  assert.equal(stats(db).turns, 4);
});

test("openStore stays quiet on a clean database and keeps the one-arg call working", (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-store-"));
  const dbPath = path.join(dir, "memory.db");
  const warnings = [];
  const db = openStore(dbPath, { warn: (message) => warnings.push(message) });
  t.after(() => {
    try {
      db.close();
    } catch {}
    fs.rmSync(dir, { recursive: true, force: true });
  });
  assert.deepEqual(warnings, []);
  const partial = db.prepare("SELECT sql FROM sqlite_master WHERE type = 'index' AND name = 'turn_hash_active'").get();
  assert.ok(partial, "a clean database still gets the active-only index");
  assert.match(partial.sql, /WHERE\s+state\s*=\s*'active'/i);
  // The default warning is a noop, so existing one-argument callers keep working.
  const again = openStore(dbPath);
  again.close();
});

test("openStore ignores inactive copies when deciding whether to install the hash index", (t) => {
  const { dbPath, db: seed } = openLegacyStore(t);
  const text = "rewound twice\n\nno active copy";
  insertTurnRow(seed, "m1", text, { state: "rewound" });
  insertTurnRow(seed, "m2", text, { state: "rewound", seq: 2 });
  seed.close();

  const db = openStore(dbPath);
  t.after(() => db.close());
  const partial = db.prepare("SELECT sql FROM sqlite_master WHERE type = 'index' AND name = 'turn_hash_active'").get();
  assert.ok(partial, "inactive copies do not block the active-only index");
  assert.match(partial.sql, /WHERE\s+state\s*=\s*'active'/i);
  // With no active copy left, re-asking the same text inserts a fresh active row.
  assert.equal(putTurn(db, { harness: "dsh", session_id: "s1", turn_key: "m3", seq: 3, text }), 1);
  assert.equal(stats(db).turns, 3);
  assert.equal(stats(db).activeTurns, 1);
});
