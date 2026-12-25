// v2 knowledge layer. Distillation only inserts; L1 maintenance owns text,
// source_turns, active_until and superseded_by; core review owns core_rank.
// Read paths only look at active_until (superseded_by is a link, not a filter).
import crypto from "node:crypto";
import { knowledgeHashText, sha1 } from "../store.mjs";
import { cleanKnowledgeText, decodeKnowledgeVector } from "../knowledge.mjs";

function encodeVec(vec) {
  if (!vec || typeof vec.length !== "number" || vec.length === 0) return null;
  const typed = vec instanceof Float32Array ? vec : Float32Array.from(vec);
  return Buffer.from(new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength));
}

export const ATOM_KINDS = ["preference", "fact", "decision", "procedure", "lesson"];

export function parseSourceTurns(value) {
  try {
    const ids = JSON.parse(value ?? "[]");
    return Array.isArray(ids) ? ids.map(Number).filter(Number.isInteger) : [];
  } catch {
    return [];
  }
}

export function cleanAtomText(text, maxChars = 160) {
  const clean = cleanKnowledgeText(text);
  if (!clean) return "";
  const chars = Array.from(clean);
  const limit = Math.max(1, Number(maxChars) || 160);
  return chars.length <= limit ? chars.join("") : chars.slice(0, Math.max(1, limit - 1)).join("") + "…";
}

export function atomHash(text) {
  return knowledgeHashText(text);
}

export function activeSql(column = "active_until") {
  return "(" + column + " IS NULL OR " + column + " > ?)";
}

export function knowledgeV2Row(row, now = Date.now()) {
  const activeUntil = row.active_until == null ? null : Number(row.active_until);
  return {
    id: String(row.id),
    text: String(row.text),
    kind: row.kind == null ? String(row.type ?? "fact") : String(row.kind),
    sourceTurns: parseSourceTurns(row.source_turns),
    activeUntil,
    supersededBy: row.superseded_by == null ? null : String(row.superseded_by),
    coreRank: row.core_rank == null ? null : Number(row.core_rank),
    updatedAt: Number(row.updated_at ?? now),
    hash: String(row.hash ?? atomHash(row.text)),
    embedVer: row.embed_ver == null ? null : String(row.embed_ver),
    expiryActive: activeUntil == null || activeUntil > now,
  };
}

export function getAtom(db, id) {
  const row = db.prepare("SELECT * FROM knowledge WHERE id = ?").get(String(id));
  return row ? knowledgeV2Row(row) : null;
}

export function recordAtomAudit(db, { knowledgeId, op, oldText = null, newText = null, detail = null, reason = null, model = null, ts = Date.now() }) {
  db.prepare(
    "INSERT INTO knowledge_audit (knowledge_id, op, old_text, new_text, detail, reason, model, ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
  ).run(String(knowledgeId), String(op), oldText == null ? null : String(oldText), newText == null ? null : String(newText), detail == null ? null : String(detail), reason == null ? null : String(reason), model == null ? null : String(model), Number(ts) || Date.now());
}

/** Insert one atom; the caller owns the transaction. No dedupe: ADD-only. */
export function insertAtomNoTx(db, { text, kind = "fact", sourceTurns = [], activeUntil = null, embedding = null, embedVer = null, model = null, now = Date.now() } = {}) {
  const clean = cleanAtomText(text);
  if (!clean) return null;
  const id = "k_" + crypto.randomUUID();
  const kindValue = ATOM_KINDS.includes(String(kind)) ? String(kind) : "fact";
  const expiry = activeUntil == null || activeUntil === "" ? null : (Number.isFinite(Number(activeUntil)) ? Number(activeUntil) : null);
  const hash = atomHash(clean);
  const ts = Number(now) || Date.now();
  db.prepare(
    "INSERT INTO knowledge (id, scope, text, context, type, importance, hash, source_turns, created_at, updated_at, embed_ver, embedding, kind, active_until, superseded_by, core_rank) VALUES (?, 'global', ?, NULL, ?, 2, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)",
  ).run(id, clean, kindValue, hash, JSON.stringify([...new Set(sourceTurns.map(Number).filter(Number.isInteger))]), ts, ts, embedVer == null ? null : String(embedVer), encodeVec(embedding), kindValue, expiry);
  recordAtomAudit(db, { knowledgeId: id, op: "add", newText: clean, detail: activeUntil == null ? null : "active_until=" + expiry, reason: "distill", model, ts });
  return id;
}

/** L1 read: active, and not one of the selected core ranks. */
export function searchL1(db, { queryVec, embedVer, limit = 20, coreMaxItems = 24, now = Date.now(), excludeIds = null } = {}) {
  if (!queryVec || !queryVec.length) return [];
  const coreMax = Math.max(0, Math.trunc(Number(coreMaxItems) || 0));
  // coreMaxItems=0 means core is disabled: every active row is L1, including
  // rows that still carry an old core_rank. The manual tool uses 0 to search
  // the whole store, so this branch must not exclude rank-bearing rows.
  const coreClause = coreMax > 0 ? " AND (core_rank IS NULL OR core_rank > ?)" : "";
  const params = coreMax > 0 ? [Number(now), String(embedVer), coreMax] : [Number(now), String(embedVer)];
  const rows = db.prepare(
    "SELECT rowid AS seq, * FROM knowledge WHERE " + activeSql() + " AND embedding IS NOT NULL AND embed_ver = ?" + coreClause,
  ).all(...params);
  const excluded = excludeIds instanceof Set ? excludeIds : new Set();
  const dim = queryVec.length;
  const scored = [];
  for (const row of rows) {
    if (excluded.has(String(row.id))) continue;
    const item = knowledgeV2Row(row, now);
    const vec = decodeKnowledgeVector(row.embedding);
    if (!vec || vec.length !== dim) continue;
    let dot = 0;
    for (let i = 0; i < dim; i += 1) dot += queryVec[i] * vec[i];
    scored.push({ seq: Number(row.seq), item: { ...item, score: dot } });
  }
  scored.sort((a, b) => b.item.score - a.item.score || a.seq - b.seq);
  return scored.slice(0, Math.max(0, Number(limit) || 0)).map((entry) => entry.item);
}

export function listCore(db, { coreMaxItems = 24, now = Date.now() } = {}) {
  const max = Math.max(0, Math.trunc(Number(coreMaxItems) || 0));
  if (max === 0) return [];
  return db.prepare(
    "SELECT * FROM knowledge WHERE " + activeSql() + " AND superseded_by IS NULL AND core_rank BETWEEN 1 AND ? ORDER BY core_rank LIMIT ?",
  ).all(Number(now), max, max).map((row) => knowledgeV2Row(row, now));
}

export function listActiveAtoms(db, { now = Date.now() } = {}) {
  return db.prepare("SELECT * FROM knowledge WHERE " + activeSql() + " ORDER BY updated_at DESC, id ASC").all(Number(now)).map((row) => knowledgeV2Row(row, now));
}

export function allAtoms(db) {
  return db.prepare("SELECT * FROM knowledge").all().map((row) => knowledgeV2Row(row));
}

/** Exact duplicate groups among currently active atoms. */
export function hashDuplicateGroups(db, { now = Date.now() } = {}) {
  const groups = db.prepare(
    "SELECT hash FROM knowledge WHERE " + activeSql() + " GROUP BY hash HAVING COUNT(*) > 1",
  ).all(Number(now));
  const out = [];
  for (const group of groups) {
    const rows = db.prepare("SELECT * FROM knowledge WHERE hash = ? AND " + activeSql() + " ORDER BY updated_at DESC, id ASC").all(String(group.hash), Number(now));
    if (rows.length > 1) out.push(rows.map((row) => knowledgeV2Row(row, now)));
  }
  return out;
}

/** Retire one atom; never delete. */
export function retireAtomNoTx(db, id, { supersededBy = null, reason = "maintenance", model = null, detail = null, now = Date.now() } = {}) {
  const atom = getAtom(db, id);
  if (!atom || atom.supersededBy) return false;
  const ts = Number(now) || Date.now();
  const changed = db.prepare("UPDATE knowledge SET active_until = ?, superseded_by = ?, updated_at = ? WHERE id = ? AND " + activeSql("active_until")).run(ts, supersededBy == null ? null : String(supersededBy), ts, String(id), ts);
  if (Number(changed.changes ?? 0) === 0) return false;
  recordAtomAudit(db, { knowledgeId: id, op: "archive", oldText: atom.text, detail: detail ?? "active_until=" + ts + (supersededBy ? "; superseded_by=" + supersededBy : ""), reason, model, ts });
  return true;
}

/** Merge loser into winner: union evidence, retire the loser, keep the winner body. */
export function mergeAtomNoTx(db, winnerId, loserId, { reason = "merge", model = null, now = Date.now() } = {}) {
  if (String(winnerId) === String(loserId)) return false;
  const winner = getAtom(db, winnerId);
  const loser = getAtom(db, loserId);
  if (!winner || !loser || !winner.expiryActive || !loser.expiryActive) return false;
  if (winner.supersededBy || loser.supersededBy) return false;
  const source = [...new Set([...winner.sourceTurns, ...loser.sourceTurns])].sort((a, b) => a - b);
  const ts = Number(now) || Date.now();
  const changed = db.prepare("UPDATE knowledge SET source_turns = ?, updated_at = ? WHERE id = ? AND " + activeSql("active_until")).run(JSON.stringify(source), ts, String(winnerId), ts);
  if (Number(changed.changes ?? 0) === 0) return false;
  const retired = retireAtomNoTx(db, loserId, { supersededBy: winnerId, reason, model, detail: "merged into " + winnerId, now: ts });
  if (!retired) return false;
  recordAtomAudit(db, { knowledgeId: winnerId, op: "update", oldText: winner.text, newText: winner.text, detail: "source_turns +" + loserId, reason, model, ts });
  return true;
}

/**
 * Apply one text rewrite. The caller passes a precomputed embedding, because
 * embedding must not happen inside the write transaction. Rechecks the target
 * after embedding (inside this transaction) and no-ops if it disappeared.
 */
export function rewriteAtomNoTx(db, id, { text, embedding, embedVer, sourceTurns = null, reason = "maintenance", model = null, now = Date.now() } = {}) {
  const atom = getAtom(db, id);
  if (!atom || !atom.expiryActive || atom.supersededBy) return false;
  const clean = cleanAtomText(text);
  if (!clean) return false;
  const ts = Number(now) || Date.now();
  const nextEmbedVer = embedding && embedVer != null ? String(embedVer) : atom.embedVer;
  const encoded = embedding && embedding.length > 0 ? encodeVec(embedding) : null;
  // A changed body must never keep the old vector; callers that cannot embed
  // the new text must skip the UPDATE instead of producing a mismatched row.
  if (!encoded && clean !== atom.text) return false;
  const source = sourceTurns == null ? atom.sourceTurns : [...new Set(sourceTurns.map(Number).filter(Number.isInteger))].sort((a, b) => a - b);
  const changed = db.prepare(
    "UPDATE knowledge SET text = ?, hash = ?, source_turns = ?, updated_at = ?, embedding = COALESCE(?, embedding), embed_ver = ? WHERE id = ? AND " + activeSql("active_until"),
  ).run(clean, atomHash(clean), JSON.stringify(source), ts, encoded, nextEmbedVer, String(id), ts);
  if (Number(changed.changes ?? 0) === 0) return false;
  recordAtomAudit(db, { knowledgeId: id, op: "update", oldText: atom.text, newText: clean, reason, model, ts });
  return true;
}

export function clearInvalidCoreRanks(db, { coreMaxItems, now = Date.now(), model = null } = {}) {
  const ts = Number(now) || Date.now();
  const max = Math.max(0, Math.trunc(Number(coreMaxItems) || 0));
  const ownTransaction = !db.isTransaction;
  if (ownTransaction) db.exec("BEGIN IMMEDIATE");
  try {
    const rows = db.prepare("SELECT * FROM knowledge WHERE core_rank IS NOT NULL").all()
      .map((row) => knowledgeV2Row(row, ts));
    if (rows.length === 0) {
      if (ownTransaction) db.exec("COMMIT");
      return 0;
    }
    // core requires at least one user-turn source. Clear that stale state here,
    // before admission: a later admission failure must not leave an ineligible
    // rank injected on every prompt until the next successful review.
    const evidence = evidenceForAtoms(db, rows);
    let cleared = 0;
    for (const row of rows) {
      let invalid = null;
      if (Number(row.coreRank) > max) invalid = "core_rank > maxItems";
      else if (row.supersededBy != null) invalid = "superseded";
      else if (row.activeUntil != null && Number(row.activeUntil) <= ts) invalid = "expired";
      else if (!evidence.get(row.id)?.hasUserTurn) invalid = "no user evidence";
      if (!invalid) continue;
      db.prepare("UPDATE knowledge SET core_rank = NULL WHERE id = ?").run(String(row.id));
      recordAtomAudit(db, { knowledgeId: row.id, op: "core", detail: "core_rank cleared (was " + row.coreRank + "); " + invalid, reason: "invalid core", model, ts });
      cleared += 1;
    }
    if (cleared > 0) {
      // Keep the surviving core ranks contiguous (1..N) even if admission is
      // skipped or fails after this cleanup.
      const remaining = db.prepare("SELECT id FROM knowledge WHERE core_rank IS NOT NULL ORDER BY core_rank").all().map((row) => String(row.id));
      applyCoreRanksNoTx(db, { rankedIds: remaining, reason: "core rank compaction", model, now: ts });
    }
    if (ownTransaction) db.exec("COMMIT");
    return cleared;
  } catch (err) {
    if (ownTransaction) db.exec("ROLLBACK");
    throw err;
  }
}

/**
 * Replace the core set in one transaction. rankedIds is already ordered by the
 * code's evidence rule; only ids in it receive 1..N. All old ranks are cleared
 * first so the partial unique index cannot collide during reordering.
 */
export function applyCoreRanksNoTx(db, { rankedIds, reason = "core review", model = null, now = Date.now() } = {}) {
  const ts = Number(now) || Date.now();
  const ids = [...new Set(rankedIds.map(String))];
  const old = new Map(db.prepare("SELECT id, core_rank FROM knowledge WHERE core_rank IS NOT NULL").all().map((row) => [String(row.id), Number(row.core_rank)]));
  db.prepare("UPDATE knowledge SET core_rank = NULL WHERE core_rank IS NOT NULL").run();
  let rank = 0;
  for (const id of ids) {
    const row = db.prepare("SELECT id, text FROM knowledge WHERE id = ? AND core_rank IS NULL AND superseded_by IS NULL AND " + activeSql()).get(id, ts);
    if (!row) continue;
    rank += 1;
    db.prepare("UPDATE knowledge SET core_rank = ? WHERE id = ?").run(rank, id);
    const previous = old.get(id);
    if (previous !== rank) {
      recordAtomAudit(db, {
        knowledgeId: id,
        op: "core",
        detail: "core_rank=" + rank + (previous == null ? "" : " (was " + previous + ")"),
        reason,
        model,
        ts,
      });
    }
  }
  for (const [id, previous] of old) {
    if (!ids.includes(id)) recordAtomAudit(db, { knowledgeId: id, op: "core", detail: "core_rank cleared (was " + previous + ")", reason, model, ts });
  }
  return rank;
}

export function evidenceForAtoms(db, atoms, { snippetsPerAtom = 2, snippetChars = 200 } = {}) {
  const ids = [...new Set(atoms.flatMap((atom) => atom.sourceTurns))].filter(Number.isInteger);
  const turnById = new Map();
  for (let i = 0; i < ids.length; i += 500) {
    const batch = ids.slice(i, i + 500);
    const rows = db.prepare("SELECT id, session_id, ts, user_text, state FROM turn WHERE id IN (" + batch.map(() => "?").join(",") + ")").all(...batch);
    for (const row of rows) turnById.set(Number(row.id), row);
  }
  const out = new Map();
  for (const atom of atoms) {
    const sessions = new Set();
    let userTurns = 0;
    let lastSupportedAt = 0;
    const snippets = [];
    for (const turnId of atom.sourceTurns) {
      const turn = turnById.get(Number(turnId));
      if (!turn || turn.state === "forgotten") continue;
      sessions.add(String(turn.session_id));
      const userText = String(turn.user_text ?? "").trim();
      if (userText) {
        userTurns += 1;
        if (snippets.length < snippetsPerAtom) snippets.push(Array.from(userText).slice(0, snippetChars).join(""));
      }
      lastSupportedAt = Math.max(lastSupportedAt, Number(turn.ts) || 0);
    }
    out.set(atom.id, { sessions: sessions.size, userTurns, lastSupportedAt, snippets, hasUserTurn: userTurns > 0 });
  }
  return out;
}

export { sha1 };
