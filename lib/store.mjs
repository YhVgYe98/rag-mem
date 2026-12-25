import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { DatabaseSync } from "node:sqlite";

// SQLite is the index side of the memory: turn rows are the only ground truth
// (append-only), chunk/vector rows are a derivative that can be dropped and
// rebuilt from them.
const SCHEMA = new URL("../docs/schema.sql", import.meta.url);

// v2 knowledge DDL. It keeps the legacy columns because old tools/tests read
// scope/type/context, but new code ignores them and uses kind/active_until/
// superseded_by/core_rank. hash is deliberately NOT unique: distillation is
// ADD-only and L1 maintenance is the only dedupe writer.
const KNOWLEDGE_DDL = `
CREATE TABLE knowledge (
  id           TEXT PRIMARY KEY,
  scope        TEXT    NOT NULL DEFAULT 'global',
  text         TEXT    NOT NULL,
  context      TEXT,
  type         TEXT    NOT NULL,
  importance   INTEGER NOT NULL DEFAULT 2,
  hash         TEXT    NOT NULL,
  source_turns TEXT    NOT NULL,
  created_at   INTEGER NOT NULL,
  updated_at   INTEGER NOT NULL,
  embed_ver    TEXT,
  embedding    BLOB,
  kind         TEXT,
  active_until INTEGER,
  superseded_by TEXT,
  core_rank    INTEGER,
  CHECK (length(text) <= 160),
  CHECK (core_rank IS NULL OR (core_rank >= 1 AND core_rank <= 24))
);
CREATE INDEX knowledge_scope ON knowledge(scope);
CREATE INDEX knowledge_embed_ver ON knowledge(embed_ver);
CREATE INDEX knowledge_hash ON knowledge(hash);
CREATE INDEX knowledge_active ON knowledge(active_until);
CREATE UNIQUE INDEX knowledge_core_rank ON knowledge(core_rank) WHERE core_rank IS NOT NULL;
`;

function sqlString(value) {
  return "'" + String(value).replace(/'/g, "''") + "'";
}

export function knowledgeHashText(text) {
  return sha1(String(text).normalize("NFKC").replace(/\s+/g, " ").trim().toLowerCase());
}

function tableColumns(db, table) {
  return db.prepare("PRAGMA table_info(" + table + ")").all().map((c) => c.name);
}

function hasUniqueHashIndex(db) {
  for (const index of db.prepare("PRAGMA index_list(knowledge)").all()) {
    if (Number(index.unique) !== 1) continue;
    const columns = db.prepare("PRAGMA index_info(" + JSON.stringify(String(index.name)) + ")").all();
    if (columns.some((column) => column.name === "hash")) return true;
  }
  return false;
}

function isV2KnowledgeShape(db) {
  const columns = tableColumns(db, "knowledge");
  if (!columns.includes("kind") || !columns.includes("active_until") || !columns.includes("superseded_by") || !columns.includes("core_rank")) return false;
  const ddl = db.prepare("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'knowledge'").get()?.sql ?? "";
  if (!/CHECK\s*\(\s*length\s*\(\s*text\s*\)\s*<=\s*160\s*\)/i.test(String(ddl))) return false;
  return !hasUniqueHashIndex(db);
}

function truncateKnowledgeText(text) {
  const chars = Array.from(String(text ?? ""));
  return chars.length <= 160 ? chars.join("") : chars.slice(0, 159).join("") + "…";
}

/**
 * One-time in-place upgrade. The knowledge table is rebuilt because SQLite
 * cannot drop the old UNIQUE(hash) constraint; every old row is preserved, its
 * hash is recomputed without scope, and a too-long old body is truncated with an
 * audit row. The database is copied first with VACUUM INTO, which includes WAL.
 */
function migrateKnowledgeV2(db, dbPath, warn) {
  const columns = tableColumns(db, "knowledge");
  // Repair an intermediate v2 database before the early return: knowledge may
  // already have every v2 column while an older audit table still lacks detail.
  const auditColumns = tableColumns(db, "knowledge_audit");
  if (auditColumns.length > 0 && !auditColumns.includes("detail")) {
    try {
      db.exec("ALTER TABLE knowledge_audit ADD COLUMN detail TEXT");
    } catch (err) {
      // Another process may have added it between the check and the ALTER.
      if (!/duplicate column name/i.test(String(err?.message))) throw err;
    }
  }
  if (isV2KnowledgeShape(db)) return;
  try {
    const backup = String(dbPath) + ".pre-v2-" + new Date().toISOString().replace(/[:.]/g, "-") + "-" + process.pid + "-" + crypto.randomUUID() + ".bak";
    db.exec("VACUUM INTO " + sqlString(backup));
    warn?.("memory: v2 schema migration backup " + backup);
  } catch (err) {
    // A backup failure must stop a destructive rebuild, not continue silently.
    throw new Error("v2 schema migration backup failed: " + err.message);
  }
  db.exec("BEGIN IMMEDIATE");
  try {
    // Another process may have completed the same migration while this one was
    // waiting for the write lock. Re-check before touching the table.
    const current = tableColumns(db, "knowledge");
    if (isV2KnowledgeShape(db)) {
      db.exec("COMMIT");
      return;
    }
    // Read the source inside the write transaction: a concurrent writer that
    // commits after the backup must still be included in the rebuild.
    const carriesV2 = current.includes("kind") && current.includes("active_until") && current.includes("superseded_by") && current.includes("core_rank");
    const old = db.prepare("SELECT * FROM knowledge").all();
    for (const index of ["knowledge_scope", "knowledge_embed_ver", "knowledge_hash", "knowledge_active", "knowledge_core", "knowledge_core_rank"]) {
      db.exec("DROP INDEX IF EXISTS " + index);
    }
    db.exec("ALTER TABLE knowledge RENAME TO knowledge_v1_migrate");
    db.exec(KNOWLEDGE_DDL);
    const insert = db.prepare(
      "INSERT INTO knowledge (id, scope, text, context, type, importance, hash, source_turns, created_at, updated_at, embed_ver, embedding, kind, active_until, superseded_by, core_rank) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
    );
    const audit = db.prepare("INSERT INTO knowledge_audit (knowledge_id, op, old_text, new_text, detail, reason, model, ts) VALUES (?, 'migrate', ?, ?, NULL, 'v2 migration', 'migration', ?)");
    const usedCoreRanks = new Set();
    for (const row of old) {
      const original = String(row.text ?? "");
      const text = truncateKnowledgeText(original);
      const truncated = Array.from(original).length > 160;
      const hash = knowledgeHashText(text);
      const kind = carriesV2 && row.kind != null && String(row.kind) ? String(row.kind) : row.type == null ? "fact" : String(row.type);
      const activeUntil = carriesV2 && row.active_until != null && Number.isFinite(Number(row.active_until)) ? Number(row.active_until) : null;
      const supersededBy = carriesV2 && row.superseded_by != null ? String(row.superseded_by) : null;
      let coreRank = carriesV2 && Number.isInteger(Number(row.core_rank)) && Number(row.core_rank) >= 1 && Number(row.core_rank) <= 24 ? Number(row.core_rank) : null;
      if (coreRank != null && usedCoreRanks.has(coreRank)) coreRank = null;
      if (coreRank != null) usedCoreRanks.add(coreRank);
      insert.run(
        String(row.id),
        row.scope == null ? "global" : String(row.scope),
        text,
        truncated ? null : row.context == null ? null : String(row.context),
        row.type == null ? "fact" : String(row.type),
        Number.isInteger(Number(row.importance)) ? Number(row.importance) : 2,
        hash,
        row.source_turns == null ? "[]" : String(row.source_turns),
        Number(row.created_at) || Date.now(),
        Number(row.updated_at) || Date.now(),
        truncated ? null : row.embed_ver == null ? null : String(row.embed_ver),
        truncated ? null : row.embedding ?? null,
        kind,
        activeUntil,
        supersededBy,
        coreRank,
      );
      if (truncated) audit.run(String(row.id), original, text, Date.now());
    }
    // Cross-scope duplicates: old hashes included scope, new hashes do not.
    // Keep the newest row, union source_turns, and drop losers (migration is a
    // one-time hard merge, unlike runtime maintenance's soft retire).
    const duplicateHashes = db.prepare("SELECT hash FROM knowledge GROUP BY hash HAVING COUNT(*) > 1").all();
    const mergeAudit = db.prepare("INSERT INTO knowledge_audit (knowledge_id, op, old_text, new_text, detail, reason, model, ts) VALUES (?, 'migrate', ?, NULL, ?, 'merged duplicate during v2 migration', 'migration', ?)");
    // These legacy tables are optional; migration runs before the full schema.
    const hasLike = tableColumns(db, "knowledge_like").length > 0;
    const hasReview = tableColumns(db, "knowledge_review").length > 0;
    for (const group of duplicateHashes) {
      const rows = db.prepare("SELECT k.id, k.text, k.source_turns, k.updated_at, m.text AS original FROM knowledge k JOIN knowledge_v1_migrate m ON m.id = k.id WHERE k.hash = ? ORDER BY k.updated_at DESC, k.id ASC").all(String(group.hash));
      // Two long atoms can share the first 160 characters after truncation.
      // They are not duplicates; keeping both is safer than deleting content.
      const originals = new Set(rows.map((row) => String(row.original ?? "")));
      if (originals.size > 1) continue;
      const winner = rows[0];
      const source = new Set();
      let newest = Number(winner.updated_at) || 0;
      for (const row of rows) {
        let ids = [];
        try { ids = JSON.parse(row.source_turns ?? "[]"); } catch { ids = []; }
        for (const id of Array.isArray(ids) ? ids : []) if (Number.isInteger(Number(id))) source.add(Number(id));
        newest = Math.max(newest, Number(row.updated_at) || 0);
      }
      db.prepare("UPDATE knowledge SET source_turns = ?, updated_at = ? WHERE id = ?").run(JSON.stringify([...source].sort((a, b) => a - b)), newest, String(winner.id));
      for (const loser of rows.slice(1)) {
        db.prepare("DELETE FROM knowledge WHERE id = ?").run(String(loser.id));
        if (hasLike) db.prepare("DELETE FROM knowledge_like WHERE knowledge_id = ?").run(String(loser.id));
        if (hasReview) db.prepare("DELETE FROM knowledge_review WHERE knowledge_id = ?").run(String(loser.id));
        mergeAudit.run(String(loser.id), String(loser.text), "merged into " + winner.id, Date.now());
      }
    }
    // Core ranks are unique by construction; an intermediate draft may contain
    // duplicates. Keep one row per rank before the unique index is recreated.
    db.exec("UPDATE knowledge SET core_rank = NULL WHERE core_rank IS NOT NULL AND rowid NOT IN (SELECT MIN(rowid) FROM knowledge WHERE core_rank IS NOT NULL GROUP BY core_rank)");
    db.exec("DROP TABLE knowledge_v1_migrate");
    db.exec("COMMIT");
  } catch (err) {
    db.exec("ROLLBACK");
    throw err;
  }
}

function migrateCursorHarness(db) {
  const columns = tableColumns(db, "distill_cursor");
  const ddl = db.prepare("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'distill_cursor'").get()?.sql ?? "";
  const correctKey = /PRIMARY\s+KEY\s*\(\s*harness\s*,\s*session_id\s*\)/i.test(String(ddl));
  if (columns.includes("harness") && correctKey) return;
  db.exec("BEGIN IMMEDIATE");
  try {
    // Same double-check as the knowledge rebuild: a concurrent process may have
    // already replaced the table while this one waited for the lock. Re-read the
    // DDL too: an intermediate table can have the harness column but the old
    // single-column primary key.
    const currentDdl = db.prepare("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'distill_cursor'").get()?.sql ?? "";
    if (tableColumns(db, "distill_cursor").includes("harness") && /PRIMARY\s+KEY\s*\(\s*harness\s*,\s*session_id\s*\)/i.test(String(currentDdl))) {
      db.exec("COMMIT");
      return;
    }
    db.exec("ALTER TABLE distill_cursor RENAME TO distill_cursor_v1_migrate");
    db.exec("CREATE TABLE distill_cursor (harness TEXT NOT NULL DEFAULT 'dsh', session_id TEXT NOT NULL, last_seq INTEGER NOT NULL, updated_at INTEGER NOT NULL, PRIMARY KEY (harness, session_id))");
    const harnessExpr = columns.includes("harness") ? "COALESCE(harness, 'dsh')" : "'dsh'";
    db.exec("INSERT INTO distill_cursor (harness, session_id, last_seq, updated_at) SELECT " + harnessExpr + ", session_id, last_seq, updated_at FROM distill_cursor_v1_migrate");
    db.exec("DROP TABLE distill_cursor_v1_migrate");
    db.exec("COMMIT");
  } catch (err) {
    db.exec("ROLLBACK");
    throw err;
  }
}

// node:sqlite defaults to a zero busy timeout, so a second writer (another dsh
// process, index_bulk, import_legacy) fails instantly instead of waiting for
// the WAL lock. Waiting is what keeps capture and the indexer from losing work.
const BUSY_TIMEOUT_MS = 5000;

// Stay below SQLite's bind-variable limit (999 on older builds, 32766 on
// current ones) for batched IN (...) queries.
const ID_BATCH = 500;

export function sha1(text) {
  return crypto.createHash("sha1").update(text).digest("hex");
}

/** Split values into non-empty fixed-size batches for IN (...) queries. */
function batchesOf(values, size = ID_BATCH) {
  const out = [];
  for (let i = 0; i < values.length; i += size) out.push(values.slice(i, i + size));
  return out;
}

function placeholders(count) {
  return new Array(count).fill("?").join(",");
}

function uniqueIntegers(values) {
  return [...new Set((values ?? []).map(Number).filter(Number.isInteger))];
}

export function openStore(dbPath, { warn } = {}) {
  fs.mkdirSync(path.dirname(dbPath), { recursive: true });
  const db = new DatabaseSync(dbPath, { timeout: BUSY_TIMEOUT_MS });
  // A legacy knowledge table lacks the v2 columns, and the new schema's
  // knowledge indexes reference them. Rebuild it before running the schema.
  const hasKnowledge = db.prepare("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'knowledge'").get();
  if (hasKnowledge) migrateKnowledgeV2(db, dbPath, warn);
  db.exec(fs.readFileSync(SCHEMA, "utf8"));
  migrateCursorHarness(db);
  // Intermediate v2 drafts created pipeline_jobs before llm_calls existed.
  const jobColumns = tableColumns(db, "pipeline_jobs");
  if (jobColumns.length > 0 && !jobColumns.includes("llm_calls")) {
    try {
      db.exec("ALTER TABLE pipeline_jobs ADD COLUMN llm_calls INTEGER NOT NULL DEFAULT 0");
    } catch (err) {
      // Another process may add the column between the check and the ALTER.
      if (!/duplicate column name/i.test(String(err?.message))) throw err;
    }
  }
  // Older v2 drafts had a non-unique core index. Core ranks are unique by
  // construction (applyCoreRanks clears then assigns), so upgrade it once.
  db.exec("DROP INDEX IF EXISTS knowledge_core");
  db.exec("UPDATE knowledge SET core_rank = NULL WHERE core_rank IS NOT NULL AND rowid NOT IN (SELECT MIN(rowid) FROM knowledge WHERE core_rank IS NOT NULL GROUP BY core_rank)");
  db.exec("CREATE UNIQUE INDEX IF NOT EXISTS knowledge_core_rank ON knowledge(core_rank) WHERE core_rank IS NOT NULL");
  // Existing knowledge tables predate the optional context column; SQLite has no
  // ADD COLUMN IF NOT EXISTS, so add it once for an in-place upgrade.
  const knowledgeColumns = db.prepare("PRAGMA table_info(knowledge)").all().map((c) => c.name);
  if (!knowledgeColumns.includes("context")) db.exec("ALTER TABLE knowledge ADD COLUMN context TEXT");
  // The durable guard is one *active* row per text hash. Older releases made
  // every hash unique, which also rejected a rewound copy of the same text, so
  // a re-asked question after a rewind (new turn_key, identical text) was
  // dropped by putTurn. Rewound/forgotten/skipped copies are history and may
  // share the hash, hence the partial index.
  db.exec("DROP INDEX IF EXISTS turn_hash_unique");
  // A database that has not been deduped yet can still hold several active rows
  // for one hash. Failing plugin startup on that older data is worse than
  // running without the index, so leave the cleanup to scripts/dedupe_turns.mjs;
  // putTurn below still checks the active hash in the meantime. Silently
  // skipping the index would leave an operator without the only evidence that
  // the durable guard is missing, so report it once through the optional
  // callback (default noop, existing callers unchanged).
  const duplicateActive = db.prepare("SELECT 1 FROM turn WHERE state = 'active' GROUP BY hash HAVING COUNT(*) > 1 LIMIT 1").get();
  if (duplicateActive) {
    if (typeof warn === "function") warn("memory: turn hash 唯一索引未建立，请跑 scripts/dedupe_turns.mjs");
  } else {
    try {
      db.exec("CREATE UNIQUE INDEX IF NOT EXISTS turn_hash_active ON turn(hash) WHERE state = 'active'");
    } catch (err) {
      // A writer can insert a duplicate between the check and the DDL. Running
      // without the index is safe (putTurn checks the active hash); failing the
      // whole plugin is not.
      if (typeof warn === "function") warn("memory: turn hash 唯一索引未建立: " + err.message);
    }
  }
  return db;
}

/** Insert one turn; idempotent on (harness, session_id, turn_key) and exact text. */
export function putTurn(db, t) {
  const hash = t.hash ?? sha1(t.text);
  // Different sessions can contain the same fork/retry of a turn. Keep the
  // first stored active copy; otherwise every fork copy would grow the search
  // corpus and could be injected again. Inactive copies of the same text are
  // earlier branches (rewound/forgotten/skipped), and a re-asked question after
  // a rewind must be stored as a new active row, so only active rows block the
  // insert. The raw session logs remain the full history.
  if (db.prepare("SELECT 1 FROM turn WHERE hash = ? AND state = 'active' LIMIT 1").get(hash)) return 0;
  const info = db.prepare(
    "INSERT OR IGNORE INTO turn (harness, session_id, turn_key, seq, project, cwd, ts, user_text, asst_text, text, chars, hash, state) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
  ).run(t.harness, t.session_id, t.turn_key, t.seq, t.project ?? null, t.cwd ?? null, t.ts ?? null, t.user_text ?? "", t.asst_text ?? "", t.text, t.chars ?? t.text.length, hash, t.state ?? "active");
  return Number(info.changes ?? 0);
}

export function turnIdOf(db, harness, sessionId, turnKey) {
  const row = db.prepare("SELECT id FROM turn WHERE harness = ? AND session_id = ? AND turn_key = ?").get(harness, sessionId, turnKey);
  return row ? row.id : null;
}

/** Turns that still need chunking (active, no chunks yet). */
export function turnsWithoutChunks(db, limit = 500) {
  return db.prepare("SELECT id, text FROM turn WHERE state = 'active' AND id NOT IN (SELECT DISTINCT turn_id FROM chunk) ORDER BY id LIMIT ?").all(Math.max(1, Math.trunc(Number(limit) || 500)));
}

/**
 * A turn whose every window was too short to embed is parked as 'skipped' so the
 * indexer neither retries it every cycle nor ranks it.
 */
export function markTurnSkipped(db, turnId) {
  db.prepare("UPDATE turn SET state = 'skipped' WHERE id = ? AND state = 'active'").run(turnId);
}

/**
 * Attach every window of one turn in a single transaction: a crash mid-way
 * leaves the turn without chunks (retried later) instead of a half-built row set.
 */
export function insertChunks(db, turnId, chunks) {
  if (chunks.length === 0) return 0;
  const stmt = db.prepare("INSERT OR IGNORE INTO chunk (turn_id, idx, char_start, char_end, ntok, text, state) VALUES (?, ?, ?, ?, ?, ?, 'pending')");
  db.exec("BEGIN IMMEDIATE");
  try {
    let inserted = 0;
    for (const c of chunks) inserted += Number(stmt.run(turnId, c.idx, c.char_start, c.char_end, c.ntok, c.text).changes ?? 0);
    db.exec("COMMIT");
    return inserted;
  } catch (err) {
    db.exec("ROLLBACK");
    throw err;
  }
}

/** Chunks waiting for a vector, in insertion order. */
export function chunksPending(db, limit = 2000) {
  return db.prepare("SELECT id, text FROM chunk WHERE state = 'pending' ORDER BY id LIMIT ?").all(Math.max(1, Math.trunc(Number(limit) || 2000)));
}

/** Subset of `ids` that is still waiting for a vector (read under the write lock). */
export function pendingChunkIds(db, ids) {
  const out = new Set();
  const unique = uniqueIntegers(ids);
  for (const batch of batchesOf(unique)) {
    const rows = db.prepare("SELECT id FROM chunk WHERE state = 'pending' AND id IN (" + placeholders(batch.length) + ")").all(...batch);
    for (const row of rows) out.add(Number(row.id));
  }
  return out;
}

/** Any commit that changes what recall can see must invalidate cached indexes. */
export function bumpIndex(db) {
  const row = db.prepare("SELECT v FROM meta WHERE k = 'index_gen'").get();
  db.prepare("INSERT INTO meta (k, v) VALUES ('index_gen', ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v").run(String(Number(row?.v ?? 0) + 1));
}

/**
 * Update chunk rows only; the caller already holds the SQLite write lock.
 * Used by the indexer so the vector-file append and the row update that names
 * it happen inside one lock window (no second process can pick the same offset).
 */
export function updateChunkVectorsNoTx(db, entries) {
  const stmt = db.prepare("UPDATE chunk SET vec_index = ?, state = 'indexed' WHERE id = ?");
  let changes = 0;
  for (const e of entries) changes += Number(stmt.run(e.vec_index, e.id).changes ?? 0);
  return changes;
}

/** Write the embed metadata that names rows in vectors-<embed_ver>.f32; no transaction. */
export function writeEmbedMetaNoTx(db, embedVer, vecCount, vecDim) {
  const set = db.prepare("INSERT INTO meta (k, v) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v");
  set.run("embed_ver", embedVer);
  set.run("vec_count", String(vecCount));
  set.run("vec_dim", String(vecDim));
  bumpIndex(db);
}

/**
 * Attach vectors: chunk id -> row index inside vectors-<embed_ver>.f32.
 * `vecCount` is the number of rows in the file after the batch was appended and
 * `vecDim` the vector width; both are persisted in the same transaction as the
 * chunk rows so the DB never lags behind (or gets ahead of) the vector file.
 */
export function setChunkVectors(db, embedVer, entries, vecCount, vecDim) {
  const rows = Number(vecCount);
  const dim = Number(vecDim);
  if (!Number.isInteger(rows) || rows < 0) throw new TypeError("setChunkVectors: vecCount must be a non-negative integer, got " + String(vecCount));
  if (!Number.isInteger(dim) || dim <= 0) throw new TypeError("setChunkVectors: vecDim must be a positive integer, got " + String(vecDim));
  db.exec("BEGIN IMMEDIATE");
  try {
    const changes = updateChunkVectorsNoTx(db, entries);
    writeEmbedMetaNoTx(db, embedVer, rows, dim);
    db.exec("COMMIT");
    return changes;
  } catch (err) {
    db.exec("ROLLBACK");
    throw err;
  }
}

/** Load the indexed half of the corpus: chunk rows joined with their turn. */
export function loadIndex(db) {
  const rows = db.prepare(
    "SELECT c.id AS chunk_id, c.turn_id, c.char_start, c.char_end, c.ntok, c.vec_index FROM chunk c JOIN turn t ON t.id = c.turn_id WHERE c.state = 'indexed' AND t.state = 'active' ORDER BY c.id",
  ).all();
  return rows;
}

/**
 * The flat vector file holds one row per appended vector, in append order; chunk
 * rows carry the row index. Truncation on rewind leaves a hole in the file, so
 * callers must read through vec_index instead of assuming the file is dense.
 */
export function loadVectors(file, dim) {
  const buf = fs.readFileSync(file);
  if (buf.length % (dim * 4) !== 0) throw new Error("vector file is not a multiple of " + dim * 4 + " bytes: " + buf.length);
  return new Float32Array(buf.buffer, buf.byteOffset, buf.length / 4);
}

/** Highest vector row a chunk row references, or -1 when nothing is indexed. */
export function maxVecIndex(db) {
  const row = db.prepare("SELECT COALESCE(MAX(vec_index), -1) AS m FROM chunk").get();
  return Number(row?.m ?? -1);
}

/** Number of leading vector rows the DB references (max vec_index + 1). */
export function maxReferencedRows(db) {
  return maxVecIndex(db) + 1;
}

/**
 * Rewind: the listed turns (identified by harness/session/turn_key) and their
 * chunks stop being recallable; the text stays in the turn row. Returns the
 * number of rows that actually changed.
 */
export function markTurnsRewound(db, harness, sessionId, turnKeys) {
  const keys = [...new Set((turnKeys ?? []).map(String))];
  if (keys.length === 0) return 0;
  db.exec("BEGIN IMMEDIATE");
  try {
    let turns = 0;
    let chunks = 0;
    for (const batch of batchesOf(keys)) {
      const ph = placeholders(batch.length);
      turns += Number(db.prepare("UPDATE turn SET state = 'rewound' WHERE harness = ? AND session_id = ? AND turn_key IN (" + ph + ") AND state = 'active'").run(harness, sessionId, ...batch).changes ?? 0);
      chunks += Number(db.prepare("UPDATE chunk SET state = 'rewound' WHERE state IN ('pending', 'indexed') AND turn_id IN (SELECT id FROM turn WHERE harness = ? AND session_id = ? AND turn_key IN (" + ph + "))").run(harness, sessionId, ...batch).changes ?? 0);
    }
    if (turns + chunks > 0) bumpIndex(db);
    db.exec("COMMIT");
    return turns + chunks;
  } catch (err) {
    db.exec("ROLLBACK");
    throw err;
  }
}

/**
 * Forget turns for good: the turn row loses its recallable state and its chunks
 * (and therefore their vector rows) are deleted. The turn text itself stays as
 * history; only the index side forgets it.
 */
export function markTurnsForgotten(db, ids) {
  const unique = uniqueIntegers(ids);
  if (unique.length === 0) return 0;
  db.exec("BEGIN IMMEDIATE");
  try {
    let turns = 0;
    let chunks = 0;
    for (const batch of batchesOf(unique)) {
      const ph = placeholders(batch.length);
      turns += Number(db.prepare("UPDATE turn SET state = 'forgotten' WHERE id IN (" + ph + ") AND state != 'forgotten'").run(...batch).changes ?? 0);
      chunks += Number(db.prepare("DELETE FROM chunk WHERE turn_id IN (" + ph + ")").run(...batch).changes ?? 0);
    }
    if (turns + chunks > 0) bumpIndex(db);
    db.exec("COMMIT");
    return turns + chunks;
  } catch (err) {
    db.exec("ROLLBACK");
    throw err;
  }
}

/**
 * Turn rows for the given ids, in one batched IN (...) query per 500 ids.
 * The column set matches what the injector/assembler needs, including the
 * character counts used by the low-information filter.
 */
export function turnMetaByIds(db, ids) {
  const unique = uniqueIntegers(ids);
  if (unique.length === 0) return new Map();
  const map = new Map();
  const sql = "SELECT id, harness, session_id, turn_key, project, cwd, ts, text, length(user_text) AS user_chars, length(asst_text) AS asst_chars FROM turn WHERE id IN (";
  for (const batch of batchesOf(unique)) {
    for (const row of db.prepare(sql + placeholders(batch.length) + ")").all(...batch)) map.set(Number(row.id), row);
  }
  return map;
}

export function getMeta(db, key) {
  const row = db.prepare("SELECT v FROM meta WHERE k = ?").get(key);
  return row ? row.v : null;
}

export function setMeta(db, key, value) {
  db.prepare("INSERT INTO meta (k, v) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v").run(key, value);
}

export function stats(db) {
  const one = (sql) => db.prepare(sql).get();
  return {
    turns: one("SELECT COUNT(*) AS n FROM turn").n,
    activeTurns: one("SELECT COUNT(*) AS n FROM turn WHERE state = 'active'").n,
    skippedTurns: one("SELECT COUNT(*) AS n FROM turn WHERE state = 'skipped'").n,
    chunks: one("SELECT COUNT(*) AS n FROM chunk").n,
    pendingChunks: one("SELECT COUNT(*) AS n FROM chunk WHERE state = 'pending'").n,
    indexedChunks: one("SELECT COUNT(*) AS n FROM chunk WHERE state = 'indexed'").n,
    chars: one("SELECT COALESCE(SUM(chars), 0) AS n FROM turn").n,
  };
}

// --- distillation helpers -------------------------------------------------
// The knowledge layer distills windows of recent turns; these two queries are
// the only turn-domain reads it needs (the atom/audit tables live in
// knowledge.mjs). Keeping them here means every write still goes through the
// one SQLite connection and its busy timeout.

/** Active dsh turns of one session after a seq cursor, newest window first. */
export function latestTurnsAfter(db, { harness = "dsh", sessionId, afterSeq = 0, limit = 8 } = {}) {
  const rows = db.prepare(
    "SELECT id, seq, project, ts, user_text, asst_text FROM turn WHERE harness = ? AND session_id = ? AND state = 'active' AND seq > ? ORDER BY seq DESC LIMIT ?",
  ).all(String(harness), String(sessionId), Number(afterSeq) || 0, Math.max(1, Math.trunc(Number(limit) || 8)));
  return rows.reverse();
}

/**
 * Active dsh turns of one session after a seq cursor, oldest window first.
 * Distillation reads the *oldest* pending turns: a newest-first window let one
 * run jump over earlier evidence that no later window could ever include, so
 * those turns were silently never distilled.
 */
export function earliestTurnsAfter(db, { harness = "dsh", sessionId, afterSeq = 0, limit = 8 } = {}) {
  return db.prepare(
    "SELECT id, seq, project, ts, user_text, asst_text FROM turn WHERE harness = ? AND session_id = ? AND state = 'active' AND seq > ? ORDER BY seq ASC LIMIT ?",
  ).all(String(harness), String(sessionId), Number(afterSeq) || 0, Math.max(1, Math.trunc(Number(limit) || 8)));
}

/** How many active turns of one session are still undistilled. */
export function countTurnsAfter(db, { harness = "dsh", sessionId, afterSeq = 0 } = {}) {
  const row = db.prepare(
    "SELECT COUNT(*) AS n FROM turn WHERE harness = ? AND session_id = ? AND state = 'active' AND seq > ?",
  ).get(String(harness), String(sessionId), Number(afterSeq) || 0);
  return Number(row?.n ?? 0);
}

/** Last distilled seq for a session; 0 when the session has never distilled. */
export function getDistillCursor(db, sessionId, harness = "dsh") {
  const row = db.prepare("SELECT last_seq FROM distill_cursor WHERE harness = ? AND session_id = ?").get(String(harness), String(sessionId));
  return Number(row?.last_seq ?? 0);
}

/** Persist distillation progress; monotonic so a retried older run cannot rewind it. */
export function setDistillCursor(db, sessionId, seq, harness = "dsh") {
  const value = Number(seq);
  if (!Number.isFinite(value)) return;
  db.prepare(
    "INSERT INTO distill_cursor (harness, session_id, last_seq, updated_at) VALUES (?, ?, ?, ?) ON CONFLICT(harness, session_id) DO UPDATE SET last_seq = MAX(last_seq, excluded.last_seq), updated_at = excluded.updated_at",
  ).run(String(harness), String(sessionId), value, Date.now());
}

/**
 * Compare-and-set the cursor. Distillation calls this inside the same
 * transaction that inserts its atoms, so a lost worker, a stale retry, or a
 * concurrent apply cannot partially advance progress. Returns false when the
 * expected value no longer matches.
 */
export function advanceDistillCursor(db, { harness = "dsh", sessionId, expected, seq }) {
  const next = Number(seq);
  const want = Number(expected);
  if (!Number.isFinite(next) || !Number.isFinite(want)) return false;
  const changed = db.prepare(
    "UPDATE distill_cursor SET last_seq = ?, updated_at = ? WHERE harness = ? AND session_id = ? AND last_seq = ?",
  ).run(next, Date.now(), String(harness), String(sessionId), want);
  if (Number(changed.changes ?? 0) > 0) return true;
  if (want !== 0) return false;
  const inserted = db.prepare(
    "INSERT INTO distill_cursor (harness, session_id, last_seq, updated_at) VALUES (?, ?, ?, ?) ON CONFLICT(harness, session_id) DO NOTHING",
  ).run(String(harness), String(sessionId), next, Date.now());
  return Number(inserted.changes ?? 0) > 0;
}

/** Highest turn seq stored for one session, or 0. */
export function maxTurnSeq(db, { harness = "dsh", sessionId } = {}) {
  const row = db.prepare("SELECT COALESCE(MAX(seq), 0) AS s FROM turn WHERE harness = ? AND session_id = ? AND state = 'active'").get(String(harness), String(sessionId));
  return Number(row?.s ?? 0);
}

/**
 * Sessions with at least one active turn after their cursor. Startup and the
 * turn/end producer use this to recover work queued before a restart.
 */
export function listUndistilledSessions(db, { limit = 20 } = {}) {
  const size = Math.max(1, Math.trunc(Number(limit) || 20));
  return db.prepare(
    "SELECT t.harness, t.session_id, MAX(t.seq) AS max_seq, MAX(t.ts) AS last_ts, COALESCE(c.last_seq, 0) AS cursor FROM turn t LEFT JOIN distill_cursor c ON c.harness = t.harness AND c.session_id = t.session_id WHERE t.state = 'active' GROUP BY t.harness, t.session_id HAVING MAX(t.seq) > COALESCE(c.last_seq, 0) ORDER BY MAX(t.ts) DESC, MAX(t.seq) DESC LIMIT ?",
  ).all(size);
}

/**
 * Forget turns for good. Unlike markTurnsForgotten this also deletes every
 * knowledge row whose full source_turns contains one of the turns, its audit
 * rows, and the turn body, all in one transaction. This is the single hard
 * delete path; a distillation worker that read a now-forgotten turn must lose
 * its whole batch (enforced in the distill apply transaction).
 */
export function forgetTurnsCompletely(db, ids) {
  const unique = uniqueIntegers(ids);
  if (unique.length === 0) return { turns: 0, chunks: 0, knowledge: 0 };
  const wanted = new Set(unique);
  let turns = 0;
  let chunks = 0;
  let knowledge = 0;
  db.exec("BEGIN IMMEDIATE");
  try {
    const derived = [];
    for (const row of db.prepare("SELECT id, source_turns FROM knowledge").all()) {
      let source = [];
      try {
        source = JSON.parse(row.source_turns ?? "[]");
      } catch {
        source = [];
      }
      if (Array.isArray(source) && source.some((id) => wanted.has(Number(id)))) derived.push(String(row.id));
    }
    for (const batch of batchesOf(unique)) {
      const ph = placeholders(batch.length);
      turns += Number(db.prepare("UPDATE turn SET state = 'forgotten', text = '', user_text = '', asst_text = '', chars = 0, project = NULL, cwd = NULL WHERE id IN (" + ph + ") AND (state != 'forgotten' OR text != '' OR user_text != '' OR asst_text != '' OR project IS NOT NULL OR cwd IS NOT NULL)").run(...batch).changes ?? 0);
      chunks += Number(db.prepare("DELETE FROM chunk WHERE turn_id IN (" + ph + ")").run(...batch).changes ?? 0);
    }
    const optionalReferences = ["knowledge_like", "knowledge_review"].filter((name) => tableColumns(db, name).length > 0);
    for (const batch of batchesOf(derived)) {
      const ph = placeholders(batch.length);
      knowledge += Number(db.prepare("DELETE FROM knowledge WHERE id IN (" + ph + ")").run(...batch).changes ?? 0);
      db.prepare("DELETE FROM knowledge_audit WHERE knowledge_id IN (" + ph + ")").run(...batch);
      for (const table of optionalReferences) db.prepare("DELETE FROM " + table + " WHERE knowledge_id IN (" + ph + ")").run(...batch);
    }
    if (turns + chunks + knowledge > 0) bumpIndex(db);
    db.exec("COMMIT");
    return { turns, chunks, knowledge };
  } catch (err) {
    db.exec("ROLLBACK");
    throw err;
  }
}
