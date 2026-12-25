import path from "node:path";
import { openStore, stats } from "../lib/store.mjs";
import { SharedTokenizer } from "../lib/engine.mjs";
import { splitTurn } from "../lib/chunks.mjs";
import { EMBED_DIR } from "./model-paths.mjs";

// Repair turns whose existing chunk rows stop before the end of the turn text.
// The running 0.3.0 plugin (old code) chunks imported turns with the tokenizer's
// 512-token truncation; m9 disables that. Each turn is replaced atomically so the
// old plugin's 30s indexer never sees the turn without chunks and re-truncates it.
const storageDir = process.env.MEMORY_DIR ?? path.join(process.env.HOME ?? "", ".dsh/storages/memory");
const apply = process.argv.includes("--apply");
const threshold = Number(process.env.GAP ?? 0);
const db = openStore(path.join(storageDir, "memory.db"));
const tokenizer = new SharedTokenizer(path.join(EMBED_DIR, "tokenizer.json"));

const rows = db.prepare(
  "SELECT t.id, t.harness, t.text, MAX(c.char_end) AS max_end FROM turn t JOIN chunk c ON c.turn_id = t.id " +
  "WHERE t.state = 'active' GROUP BY t.id HAVING t.text <> '' AND (LENGTH(t.text) - MAX(c.char_end)) > ? ORDER BY t.id",
).all(threshold);
const byHarness = new Map();
let chars = 0;
for (const r of rows) {
  byHarness.set(r.harness, (byHarness.get(r.harness) ?? 0) + 1);
  chars += r.text.length;
}
console.log("repair candidates", rows.length, JSON.stringify([...byHarness]), "chars", chars, apply ? "APPLY" : "DRY-RUN");

const del = db.prepare("DELETE FROM chunk WHERE turn_id = ?");
const ins = db.prepare(
  "INSERT INTO chunk (turn_id, idx, char_start, char_end, ntok, text, state) VALUES (?, ?, ?, ?, ?, ?, 'pending')",
);
let replacedTurns = 0;
let insertedChunks = 0;
let skipped = 0;
for (const r of rows) {
  const parts = await splitTurn(r.text, tokenizer.get(), { window: 256, stride: 224, minChars: 8 });
  if (parts.length === 0) { skipped += 1; continue; }
  if (!apply) {
    insertedChunks += parts.length;
    replacedTurns += 1;
    continue;
  }
  db.exec("BEGIN IMMEDIATE");
  try {
    del.run(r.id);
    for (const c of parts) ins.run(r.id, c.idx, c.char_start, c.char_end, c.ntok, c.text);
    db.exec("COMMIT");
  } catch (err) {
    try { db.exec("ROLLBACK"); } catch {}
    throw err;
  }
  replacedTurns += 1;
  insertedChunks += parts.length;
  if (replacedTurns % 100 === 0) console.log("replaced", replacedTurns, "/", rows.length);
}
console.log("done", JSON.stringify({ replacedTurns, insertedChunks, skipped }), JSON.stringify(stats(db)));
