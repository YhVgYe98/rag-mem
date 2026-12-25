import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { DatabaseSync } from "node:sqlite";
import { sha1 } from "../lib/store.mjs";

// scripts/dedupe_turns.mjs is the only code in the repo that deletes turn rows,
// so it gets a regression test of its own. Each case runs the real script as a
// child process against a throwaway database in the OS temp dir, never the live
// memory database.

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const SCRIPT = path.join(ROOT, "scripts", "dedupe_turns.mjs");
const SCHEMA = path.join(ROOT, "docs", "schema.sql");

function makeDb(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-dedupe-"));
  const dbPath = path.join(dir, "memory.db");
  const db = new DatabaseSync(dbPath);
  db.exec(fs.readFileSync(SCHEMA, "utf8"));
  db.exec("DROP INDEX IF EXISTS turn_hash_active");
  db.exec("DROP INDEX IF EXISTS turn_hash_unique");
  t.after(() => {
    try {
      db.close();
    } catch {}
    fs.rmSync(dir, { recursive: true, force: true });
  });
  return { dir, dbPath, db };
}

function addTurn(db, { key, text, state = "active", seq = 1, session = "s1", chunks = 1 }) {
  const info = db.prepare(
    "INSERT INTO turn (harness, session_id, turn_key, seq, project, cwd, ts, user_text, asst_text, text, chars, hash, state) VALUES ('dsh', ?, ?, ?, NULL, NULL, 1, '', '', ?, ?, ?, ?)",
  ).run(session, key, seq, text, text.length, sha1(text), state);
  const turnId = Number(info.lastInsertRowid);
  for (let i = 0; i < chunks; i += 1) {
    db.prepare("INSERT INTO chunk (turn_id, idx, char_start, char_end, ntok, text, state) VALUES (?, ?, 0, 1, 1, 'c', 'pending')").run(turnId, i);
  }
  return turnId;
}

// Three hashes that a pre-partial-index database could contain: duplicate
// active rows (foldable), active + rewound (history copy must survive), and two
// rewound copies (both are old branches, nothing may be deleted). Plus one
// unrelated turn that must stay untouched.
function seed(db) {
  const ids = {};
  ids.dupFirst = addTurn(db, { key: "m1", text: "dup\n\nactive", chunks: 2 });
  ids.dupSecond = addTurn(db, { key: "m2", text: "dup\n\nactive", seq: 2, chunks: 1 });
  ids.mixedActive = addTurn(db, { key: "m3", text: "mixed\n\nbranch", seq: 3, chunks: 1 });
  ids.mixedRewound = addTurn(db, { key: "m4", text: "mixed\n\nbranch", seq: 4, state: "rewound", chunks: 1 });
  ids.rewoundFirst = addTurn(db, { key: "m5", text: "history\n\nonly", seq: 5, state: "rewound", chunks: 0 });
  ids.rewoundSecond = addTurn(db, { key: "m6", text: "history\n\nonly", seq: 6, state: "rewound", chunks: 0 });
  ids.unique = addTurn(db, { key: "m7", text: "unique\n\nturn", seq: 7, chunks: 1 });
  return ids;
}

function run(dbPath, args) {
  return spawnSync(process.execPath, [SCRIPT, ...args], {
    cwd: ROOT,
    env: { ...process.env, MEMORY_DB: dbPath },
    encoding: "utf8",
  });
}

function numberField(stdout, name) {
  const match = stdout.match(new RegExp('"' + name + '":\\s*(\\d+)'));
  assert.ok(match, name + " missing from script output");
  return Number(match[1]);
}

test("dedupe_turns.mjs --apply folds duplicate active rows and keeps history copies", (t) => {
  const { dbPath, db } = makeDb(t);
  const ids = seed(db);
  db.close();

  const result = run(dbPath, ["--apply"]);
  assert.equal(result.status, 0, result.stderr);
  assert.equal(numberField(result.stdout, "duplicateGroups"), 1);
  assert.equal(numberField(result.stdout, "duplicateRows"), 2);
  assert.equal(numberField(result.stdout, "deletedTurns"), 1);
  assert.equal(numberField(result.stdout, "deletedChunks"), 1);
  assert.equal(numberField(result.stdout, "remainingDuplicateHashes"), 0);
  assert.equal(numberField(result.stdout, "foreignKeyErrors"), 0);

  const after = new DatabaseSync(dbPath);
  t.after(() => after.close());
  const rows = after.prepare("SELECT turn_key, state FROM turn ORDER BY id").all();
  assert.deepEqual(rows.map((row) => row.turn_key + ":" + row.state), [
    "m1:active",
    "m3:active",
    "m4:rewound",
    "m5:rewound",
    "m6:rewound",
    "m7:active",
  ]);
  // The folded turn's chunks cascade, the canonical turn keeps its own.
  assert.equal(after.prepare("SELECT COUNT(*) AS n FROM chunk WHERE turn_id = ?").get(ids.dupSecond).n, 0);
  assert.equal(after.prepare("SELECT COUNT(*) AS n FROM chunk WHERE turn_id = ?").get(ids.dupFirst).n, 2);
  assert.equal(after.prepare("SELECT COUNT(*) AS n FROM chunk").get().n, 5);
  assert.equal(after.prepare("PRAGMA foreign_key_check").all().length, 0);
  // The durable guard left behind is the active-only index, not the old full
  // hash index that also rejected history copies.
  const indexes = after.prepare("SELECT name, sql FROM sqlite_master WHERE type = 'index' AND tbl_name = 'turn'").all();
  const partial = indexes.find((index) => index.name === "turn_hash_active");
  assert.ok(partial, "partial active-hash index installed");
  assert.match(partial.sql, /WHERE\s+state\s*=\s*'active'/i);
  assert.equal(indexes.some((index) => index.name === "turn_hash_unique"), false);
});

test("dedupe_turns.mjs --apply is idempotent", (t) => {
  const { dbPath, db } = makeDb(t);
  seed(db);
  db.close();
  assert.equal(run(dbPath, ["--apply"]).status, 0);

  const second = run(dbPath, ["--apply"]);
  assert.equal(second.status, 0, second.stderr);
  assert.equal(numberField(second.stdout, "duplicateGroups"), 0);
  assert.equal(numberField(second.stdout, "deletedTurns"), 0);
  assert.equal(numberField(second.stdout, "deletedChunks"), 0);
  assert.equal(numberField(second.stdout, "remainingDuplicateHashes"), 0);
  const after = new DatabaseSync(dbPath);
  t.after(() => after.close());
  assert.equal(after.prepare("SELECT COUNT(*) AS n FROM turn").get().n, 6);
  assert.equal(after.prepare("SELECT COUNT(*) AS n FROM chunk").get().n, 5);
});

test("dedupe_turns.mjs dry run reports duplicate active rows and changes nothing", (t) => {
  const { dbPath, db } = makeDb(t);
  seed(db);
  db.close();

  const result = run(dbPath, []);
  assert.equal(result.status, 0, result.stderr);
  assert.equal(numberField(result.stdout, "duplicateGroups"), 1);
  assert.equal(numberField(result.stdout, "duplicateRows"), 2);
  assert.match(result.stdout, /"apply": false/);
  assert.match(result.stdout, /dry run/);
  const after = new DatabaseSync(dbPath);
  t.after(() => after.close());
  assert.equal(after.prepare("SELECT COUNT(*) AS n FROM turn").get().n, 7);
  assert.equal(after.prepare("SELECT COUNT(*) AS n FROM chunk").get().n, 6);
});

test("dedupe_turns.mjs dry run leaves a legacy full-hash index untouched", (t) => {
  const { dbPath, db } = makeDb(t);
  addTurn(db, { key: "m1", text: "legacy\n\nclean", chunks: 1 });
  db.exec("CREATE UNIQUE INDEX turn_hash_unique ON turn(hash)");
  db.close();
  const before = fs.statSync(dbPath);

  // openStore would replace turn_hash_unique with the active-only index. A dry
  // run must not migrate the store just to print a count.
  const result = run(dbPath, []);
  assert.equal(result.status, 0, result.stderr);
  assert.equal(numberField(result.stdout, "duplicateGroups"), 0);
  assert.match(result.stdout, /"apply": false/);
  const after = fs.statSync(dbPath);
  assert.equal(after.size, before.size);
  assert.equal(after.mtimeMs, before.mtimeMs);

  const check = new DatabaseSync(dbPath, { readOnly: true });
  t.after(() => check.close());
  const names = check.prepare("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'turn'").all().map((index) => index.name);
  assert.equal(names.includes("turn_hash_unique"), true, "dry run migrated the legacy index");
  assert.equal(names.includes("turn_hash_active"), false);
});

test("dedupe_turns.mjs dry run installs no index and repeats identically", (t) => {
  const { dbPath, db } = makeDb(t);
  seed(db);
  db.close();

  const first = run(dbPath, []);
  assert.equal(first.status, 0, first.stderr);
  assert.equal(numberField(first.stdout, "duplicateGroups"), 1);
  assert.equal(numberField(first.stdout, "duplicateRows"), 2);
  const second = run(dbPath, []);
  assert.equal(second.status, 0, second.stderr);
  // A dry run must leave no state behind: same report, same rows, same schema.
  assert.equal(second.stdout, first.stdout);

  const after = new DatabaseSync(dbPath, { readOnly: true });
  t.after(() => after.close());
  assert.equal(after.prepare("SELECT COUNT(*) AS n FROM turn").get().n, 7);
  assert.equal(after.prepare("SELECT COUNT(*) AS n FROM chunk").get().n, 6);
  const names = after.prepare("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'turn'").all().map((index) => index.name);
  assert.equal(names.includes("turn_hash_active"), false);
  assert.equal(names.includes("turn_hash_unique"), false);
});

test("dedupe_turns.mjs accepts MEMORY_DIR like the other scripts", (t) => {
  const { dir, db } = makeDb(t);
  seed(db);
  db.close();
  const result = spawnSync(process.execPath, [SCRIPT], {
    cwd: ROOT,
    env: { ...process.env, MEMORY_DB: "", MEMORY_DIR: dir },
    encoding: "utf8",
  });
  assert.equal(result.status, 0, result.stderr);
  assert.equal(numberField(result.stdout, "duplicateGroups"), 1);
  assert.match(result.stdout, new RegExp(JSON.stringify(path.join(dir, "memory.db"))));
});

test("dedupe_turns.mjs dry run reports a missing database without creating it", (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-missing-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const storage = path.join(dir, "memory");
  const dbPath = path.join(storage, "memory.db");

  const result = run(dbPath, []);
  assert.equal(result.status, 1);
  assert.match(result.stderr, /database not found/);
  assert.equal(fs.existsSync(storage), false, "dry run created the store");
});
