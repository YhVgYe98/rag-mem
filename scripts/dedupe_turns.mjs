// Collapse duplicate *active* turn rows, keeping one canonical active row per
// text hash. Inactive copies (rewound/forgotten/skipped) are earlier branches of
// the same text and are left alone.
//
//   node scripts/dedupe_turns.mjs              # dry run
//   node scripts/dedupe_turns.mjs --apply      # delete duplicate active rows
//   MEMORY_DB=/tmp/copy.db node scripts/... --apply
//   MEMORY_DIR=/tmp/storage node scripts/... --apply
//
// The canonical row is the earliest active row in the group. Chunk rows cascade
// with the deleted turn rows. The vector file is append-only, so deleting a
// chunk leaves an unused (hole) vector row; that is intentional and already
// handled by the vec_index indirection. After the cleanup a partial unique index
// turn_hash_active ON turn(hash) WHERE state='active' is installed (and the
// full-hash index older releases created is dropped), so one active row per text
// survives while history copies keep their rows.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { openStore, bumpIndex } from "../lib/store.mjs";

const DB_PATH = process.env.MEMORY_DB
  || path.join(process.env.MEMORY_DIR || path.join(os.homedir(), ".dsh/storages/memory"), "memory.db");
const APPLY = process.argv.includes("--apply");
const VACUUM = process.argv.includes("--vacuum");

// A dry run must not touch the store: openStore applies schema migrations (and,
// after the partial-index change, also swaps the hash index), so merely
// inspecting a live database rewrote it and opened WAL. A read-only connection
// answers the duplicate query and nothing else.
function openDryRunStore(dbPath) {
  if (!fs.existsSync(dbPath)) {
    console.error("database not found: " + dbPath + " (run the plugin or an importer first)");
    process.exit(1);
  }
  return new DatabaseSync(dbPath, { readOnly: true });
}

const db = APPLY ? openStore(DB_PATH) : openDryRunStore(DB_PATH);
db.exec("PRAGMA foreign_keys = ON");
const count = (sql, ...args) => Number(db.prepare(sql).get(...args).n ?? 0);
// duplicateGroups/duplicateRows keep their old names but now count active rows
// only: those are the only hashes that may not repeat.
const groups = db.prepare("SELECT hash, COUNT(*) AS n FROM turn WHERE state = 'active' GROUP BY hash HAVING COUNT(*) > 1 ORDER BY n DESC, hash").all();
const rows = groups.reduce((sum, g) => sum + Number(g.n), 0);
console.log(JSON.stringify({ db: DB_PATH, duplicateGroups: groups.length, duplicateRows: rows, apply: APPLY }, null, 2));
for (const g of groups.slice(0, 10)) console.log(" ", g.hash.slice(0, 12), "rows=" + g.n);

if (!APPLY) {
  console.log("dry run; pass --apply to delete duplicate active rows");
  db.close();
  process.exit(0);
}

let deletedTurns = 0;
let deletedChunks = 0;
db.exec("BEGIN IMMEDIATE");
try {
  for (const group of groups) {
    const candidates = db.prepare("SELECT id FROM turn WHERE hash = ? AND state = 'active' ORDER BY id").all(group.hash);
    for (const row of candidates.slice(1)) {
      const chunkCount = count("SELECT COUNT(*) AS n FROM chunk WHERE turn_id = ?", row.id);
      const changes = Number(db.prepare("DELETE FROM turn WHERE id = ?").run(row.id).changes ?? 0);
      if (changes) {
        deletedTurns += changes;
        deletedChunks += chunkCount;
      }
    }
  }
  // History copies may share a hash, so only active rows can be guarded. The
  // full-hash index older releases installed blocked exactly those copies; swap
  // it for the partial one inside the same lock window, so no writer can slip a
  // duplicate between the delete and the index creation.
  db.exec("DROP INDEX IF EXISTS turn_hash_unique");
  db.exec("CREATE UNIQUE INDEX IF NOT EXISTS turn_hash_active ON turn(hash) WHERE state = 'active'");
  if (deletedTurns + deletedChunks > 0) bumpIndex(db);
  db.exec("COMMIT");
} catch (err) {
  db.exec("ROLLBACK");
  throw err;
}
// History copies kept on purpose: a hash shared with an inactive duplicate is
// exactly what the old group-wise fold used to delete.
const keptInactive = count(
  "SELECT COUNT(*) AS n FROM turn t WHERE t.state != 'active' AND EXISTS (SELECT 1 FROM turn o WHERE o.hash = t.hash AND o.id != t.id)",
);
// The invariant is active-only; inactive hashes repeating is expected state.
const remaining = count("SELECT COUNT(*) AS n FROM (SELECT hash FROM turn WHERE state = 'active' GROUP BY hash HAVING COUNT(*) > 1)");
const fkErrors = db.prepare("PRAGMA foreign_key_check").all();
console.log(JSON.stringify({ deletedTurns, deletedChunks, keptInactive, remainingDuplicateHashes: remaining, foreignKeyErrors: fkErrors.length }, null, 2));
if (VACUUM) {
  db.exec("VACUUM");
  console.log("vacuumed");
}
db.close();
