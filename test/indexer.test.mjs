import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { getMeta, insertChunks, openStore, putTurn, setMeta, turnIdOf } from "../lib/store.mjs";
import { embedPendingChunks, reconcileVectors } from "../lib/indexer.mjs";

// The indexer is the only writer of the flat vector file. These tests run it
// against a temporary database and a fake embedder (dim 4, deterministic
// vectors), so no model is loaded and nothing touches ~/.dsh.

const DIM = 4;

function vecFor(text) {
  const v = new Float32Array(DIM);
  let h = 7;
  for (let i = 0; i < text.length; i++) h = (h * 31 + text.charCodeAt(i)) >>> 0;
  for (let i = 0; i < DIM; i++) v[i] = ((h >>> (i * 8)) & 0xff) / 255;
  return v;
}

function fakeEmbedder({ onEmbed } = {}) {
  return {
    embed: async (texts) => {
      if (onEmbed) await onEmbed(texts);
      return texts.map((t) => ({ vec: vecFor(t), nTok: 1 }));
    },
  };
}

function makeStore(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-indexer-"));
  const dbPath = path.join(dir, "memory.db");
  const db = openStore(dbPath);
  const vecPath = path.join(dir, "vectors-fake-v1.f32");
  t.after(() => {
    try {
      db.close();
    } catch {}
    fs.rmSync(dir, { recursive: true, force: true });
  });
  return { dir, dbPath, db, vecPath };
}

function addTurn(db, key, texts) {
  putTurn(db, { harness: "dsh", session_id: "s1", turn_key: key, seq: 1, ts: 1, project: "p", cwd: "/tmp", text: texts.join("\n\n") });
  const turnId = turnIdOf(db, "dsh", "s1", key);
  insertChunks(db, turnId, texts.map((text, i) => ({ idx: i, char_start: 0, char_end: text.length, ntok: 1, text })));
  return turnId;
}

function rowsInFile(vecPath) {
  try {
    return fs.statSync(vecPath).size / (DIM * 4);
  } catch (err) {
    if (err.code === "ENOENT") return 0;
    throw err;
  }
}

function fileVectors(vecPath) {
  const buf = fs.readFileSync(vecPath);
  const out = [];
  for (let i = 0; i < buf.length / (DIM * 4); i++) out.push(new Float32Array(buf.buffer, buf.byteOffset + i * DIM * 4, DIM).slice());
  return out;
}

function chunkRows(db) {
  return db.prepare("SELECT id, text, vec_index, state FROM chunk ORDER BY id").all();
}

const embed = (opts) => embedPendingChunks({ store: opts.db, embedder: opts.embedder, vecPath: opts.vecPath, embedVer: "fake-v1", dim: DIM, ...opts.extra });

test("embedPendingChunks appends contiguous rows and records vec_count across batches", async (t) => {
  const s = makeStore(t);
  const texts = ["alpha", "beta", "gamma", "delta", "epsilon"];
  addTurn(s.db, "m1", texts);
  const res = await embedPendingChunks({ store: s.db, embedder: fakeEmbedder(), vecPath: s.vecPath, embedVer: "fake-v1", dim: DIM, batchSize: 2 });
  assert.deepEqual(res, { done: 5, vecCount: 5 });
  assert.equal(rowsInFile(s.vecPath), 5);
  const rows = chunkRows(s.db);
  assert.deepEqual(rows.map((r) => r.vec_index), [0, 1, 2, 3, 4]);
  assert.deepEqual(rows.map((r) => r.state), ["indexed", "indexed", "indexed", "indexed", "indexed"]);
  assert.equal(getMeta(s.db, "vec_count"), "5");
  assert.equal(getMeta(s.db, "vec_dim"), String(DIM));
  assert.equal(getMeta(s.db, "embed_ver"), "fake-v1");
  const vecs = fileVectors(s.vecPath);
  rows.forEach((row, i) => assert.deepEqual(Array.from(vecs[i]), Array.from(vecFor(row.text))));
  // Nothing pending: the second pass appends nothing.
  const again = await embedPendingChunks({ store: s.db, embedder: fakeEmbedder(), vecPath: s.vecPath, embedVer: "fake-v1", dim: DIM });
  assert.deepEqual(again, { done: 0, vecCount: 5 });
  assert.equal(rowsInFile(s.vecPath), 5);
});

test("reconcileVectors truncates orphan tail rows and syncs vec_count", async (t) => {
  const s = makeStore(t);
  addTurn(s.db, "m1", ["a", "b"]);
  await embedPendingChunks({ store: s.db, embedder: fakeEmbedder(), vecPath: s.vecPath, embedVer: "fake-v1", dim: DIM });
  // A crash after appendFileSync but before the DB commit leaves rows the DB
  // does not reference; a later append must not start on top of them.
  fs.appendFileSync(s.vecPath, Buffer.alloc(2 * DIM * 4));
  assert.equal(rowsInFile(s.vecPath), 4);
  assert.deepEqual(reconcileVectors(s.db, s.vecPath, DIM), { rows: 2, referenced: 2, truncated: true });
  assert.equal(rowsInFile(s.vecPath), 2);
  assert.equal(getMeta(s.db, "vec_count"), "2");
});

test("reconcileVectors repairs a vec_count that lags the chunk rows", async (t) => {
  const s = makeStore(t);
  addTurn(s.db, "m1", ["a", "b"]);
  await embedPendingChunks({ store: s.db, embedder: fakeEmbedder(), vecPath: s.vecPath, embedVer: "fake-v1", dim: DIM });
  // The old indexer could commit chunk rows and then die before writing
  // vec_count; reconcile trusts the DB rows and the file, not the stale meta.
  setMeta(s.db, "vec_count", "0");
  assert.deepEqual(reconcileVectors(s.db, s.vecPath, DIM), { rows: 2, referenced: 2, truncated: false });
  assert.equal(getMeta(s.db, "vec_count"), "2");
});

test("reconcileVectors fails when the file is shorter than the referenced rows", async (t) => {
  const s = makeStore(t);
  addTurn(s.db, "m1", ["a", "b"]);
  await embedPendingChunks({ store: s.db, embedder: fakeEmbedder(), vecPath: s.vecPath, embedVer: "fake-v1", dim: DIM });
  fs.truncateSync(s.vecPath, DIM * 4); // one of two rows gone
  assert.throws(() => reconcileVectors(s.db, s.vecPath, DIM), /reference 2/);
  // The indexer must refuse to run on a short file instead of scoring zeros.
  await assert.rejects(embed(s), /reference 2/);
});

test("a crash-orphaned tail is truncated before new chunks are appended", async (t) => {
  const s = makeStore(t);
  addTurn(s.db, "m1", ["a", "b"]);
  await embedPendingChunks({ store: s.db, embedder: fakeEmbedder(), vecPath: s.vecPath, embedVer: "fake-v1", dim: DIM });
  fs.appendFileSync(s.vecPath, Buffer.alloc(2 * DIM * 4)); // orphan tail from a crash
  addTurn(s.db, "m2", ["c", "d"]);
  const res = await embedPendingChunks({ store: s.db, embedder: fakeEmbedder(), vecPath: s.vecPath, embedVer: "fake-v1", dim: DIM });
  assert.deepEqual(res, { done: 2, vecCount: 4 });
  assert.equal(rowsInFile(s.vecPath), 4);
  const rows = chunkRows(s.db);
  assert.deepEqual(rows.map((r) => r.vec_index), [0, 1, 2, 3]);
  assert.deepEqual(rows.map((r) => r.text), ["a", "b", "c", "d"]);
  assert.equal(getMeta(s.db, "vec_count"), "4");
});

test("embedPendingChunks skips chunks another process indexed mid-embed", async (t) => {
  const s = makeStore(t);
  addTurn(s.db, "m1", ["a", "b", "c"]);
  const first = chunkRows(s.db)[0];
  let hooked = false;
  const onEmbed = async () => {
    if (hooked) return;
    hooked = true;
    // A second process (another dsh profile, index_bulk) commits a vector while
    // our embedder is still running, before we take the write lock.
    const other = new DatabaseSync(s.dbPath, { timeout: 5000 });
    try {
      fs.appendFileSync(s.vecPath, Buffer.from(new Float32Array(vecFor(first.text)).buffer));
      other.exec("BEGIN IMMEDIATE");
      other.prepare("UPDATE chunk SET vec_index = 0, state = 'indexed' WHERE id = ?").run(Number(first.id));
      other.prepare("INSERT INTO meta (k, v) VALUES ('vec_count', '1') ON CONFLICT(k) DO UPDATE SET v = excluded.v").run();
      other.prepare("INSERT INTO meta (k, v) VALUES ('vec_dim', '4') ON CONFLICT(k) DO UPDATE SET v = excluded.v").run();
      other.exec("COMMIT");
    } finally {
      other.close();
    }
  };
  const res = await embedPendingChunks({ store: s.db, embedder: fakeEmbedder({ onEmbed }), vecPath: s.vecPath, embedVer: "fake-v1", dim: DIM, batchSize: 8 });
  // Only the two still-pending chunks are appended, and they start above the row
  // the other process already wrote.
  assert.deepEqual(res, { done: 2, vecCount: 3 });
  const rows = chunkRows(s.db);
  assert.deepEqual(rows.map((r) => r.vec_index), [0, 1, 2]);
  assert.deepEqual(rows.map((r) => r.state), ["indexed", "indexed", "indexed"]);
  assert.equal(rowsInFile(s.vecPath), 3);
  assert.equal(getMeta(s.db, "vec_count"), "3");
  const vecs = fileVectors(s.vecPath);
  rows.forEach((row, i) => assert.deepEqual(Array.from(vecs[i]), Array.from(vecFor(row.text))));
});

test("reconcileVectors takes the write lock so it cannot truncate a live append", async (t) => {
  const s = makeStore(t);
  addTurn(s.db, "m1", ["a", "b"]);
  await embedPendingChunks({ store: s.db, embedder: fakeEmbedder(), vecPath: s.vecPath, embedVer: "fake-v1", dim: DIM });
  const lock = new DatabaseSync(s.dbPath, { timeout: 100 });
  const other = new DatabaseSync(s.dbPath, { timeout: 100 });
  try {
    lock.exec("BEGIN IMMEDIATE");
    const started = performance.now();
    assert.throws(() => reconcileVectors(other, s.vecPath, DIM), /locked/);
    assert.ok(performance.now() - started >= 80, "reconcile should wait for the writer");
    lock.exec("ROLLBACK");
    assert.deepEqual(reconcileVectors(other, s.vecPath, DIM), { rows: 2, referenced: 2, truncated: false });
  } finally {
    lock.close();
    other.close();
  }
});

test("reconcileVectors on an empty store is a no-op", (t) => {
  const s = makeStore(t);
  assert.deepEqual(reconcileVectors(s.db, s.vecPath, DIM), { rows: 0, referenced: 0, truncated: false });
  assert.equal(fs.existsSync(s.vecPath), false);
  assert.equal(getMeta(s.db, "vec_count"), "0");
});
