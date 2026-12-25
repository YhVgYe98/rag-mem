// Knowledge atoms: the distilled, mutable layer above raw turns.
//
// Raw turns stay the append-only ground truth ("what was said"); atoms are
// derived, correctable, and cheap to retrieve because each one gets a single
// embedding. That is what lets the plugin inject a handful of atoms per turn
// without recalling whole passages. Every mutation is audited; deletion is real
// (the user asked for hard deletes) but the audit row keeps the old text.
import crypto from "node:crypto";
import { getMeta, sha1 } from "./store.mjs";
import { rerankCandidates } from "./retrieval.mjs";

export const KNOWLEDGE_TYPES = ["preference", "fact", "decision", "procedure", "lesson"];

function textOrEmpty(text) {
  return typeof text === "string" ? text : "";
}

/** Whitespace-collapsed text used for hashing and comparisons. */
export function normalizeKnowledgeText(text) {
  return textOrEmpty(text).normalize("NFKC").replace(/\s+/g, " ").trim();
}

/** Visible characters (Unicode code points), whitespace excluded. */
export function knowledgeCharCount(text) {
  return Array.from(textOrEmpty(text).replace(/\s+/g, "")).length;
}

/**
 * Clean one atom for storage: normalize unicode, fold newlines, strip a stray
 * list marker / wrapping quotes a model added out of habit. The result is what
 * gets stored and later injected, so it must read as a standalone sentence.
 */
export function cleanKnowledgeText(text) {
  let value = textOrEmpty(text).normalize("NFKC").replace(/\r?\n+/g, " ");
  value = value.replace(/^\s*(?:[-*•]|\d{1,3}[.)、])\s+/, "");
  value = value.replace(/\s+/g, " ").trim();
  if (value.length >= 2 && ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("“") && value.endsWith("”")))) {
    value = value.slice(1, -1).trim();
  }
  return value;
}

/** Exact-duplicate guard key: scope + normalized case-folded text. */
/** Optional applicability text: free-form and normalized; callers bound it. */
export function cleanKnowledgeContext(text, maxChars = Infinity) {
  const clean = cleanKnowledgeText(text);
  if (!clean) return "";
  if (!Number.isFinite(Number(maxChars))) return clean;
  const chars = Array.from(clean);
  const limit = Math.max(1, Number(maxChars));
  if (chars.length <= limit) return clean;
  return chars.slice(0, Math.max(1, limit - 1)).join("") + "…";
}

/**
 * Fit optional context into the atom's single overall character budget. Text is
 * the load-bearing part, so context yields first; an empty remainder means no
 * context is stored.
 */
export function fitKnowledgeContext(text, context, maxChars = Infinity) {
  const clean = cleanKnowledgeContext(context);
  if (!clean) return "";
  if (!Number.isFinite(Number(maxChars))) return clean;
  const remaining = Number(maxChars) - knowledgeCharCount(text);
  if (remaining <= 0) return "";
  return cleanKnowledgeContext(clean, remaining);
}

/** Canonical embedding text; context participates, so atoms with the same body are distinguishable. */
export function knowledgeEmbeddingText({ text = "", context = null } = {}) {
  const clean = cleanKnowledgeText(text);
  const cleanContext = cleanKnowledgeContext(context);
  return cleanContext ? clean + "\ncontext: " + cleanContext : clean;
}

/** ISO-like local date used only for the injected provenance prefix. */
export function formatKnowledgeDate(ts) {
  const value = Number(ts);
  if (!Number.isFinite(value)) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return new Intl.DateTimeFormat("sv-SE", { year: "numeric", month: "2-digit", day: "2-digit" }).format(date);
}

export function knowledgeHash(_scope, text) {
  // Memory is shared by every agent and workspace; the legacy scope argument is
  // kept for API compatibility but no longer partitions the hash space.
  return sha1(normalizeKnowledgeText(text).toLowerCase());
}

export function encodeKnowledgeVector(vec) {
  if (!vec || typeof vec.length !== "number" || vec.length === 0) return null;
  const view = new Uint8Array(vec.buffer, vec.byteOffset, vec.byteLength);
  return Buffer.from(view); // Buffer.from(Uint8Array) copies
}

export function decodeKnowledgeVector(blob) {
  if (!blob) return null;
  const bytes = blob instanceof Uint8Array ? blob : Uint8Array.from(blob);
  if (bytes.byteLength === 0 || bytes.byteLength % 4 !== 0) return null;
  const copy = new Uint8Array(bytes);
  return new Float32Array(copy.buffer, 0, copy.byteLength / 4);
}

function parseSourceTurns(value) {
  try {
    const ids = JSON.parse(value);
    return Array.isArray(ids) ? ids.map(Number).filter(Number.isInteger) : [];
  } catch {
    return [];
  }
}

export function knowledgeRow(row) {
  return {
    id: String(row.id),
    scope: String(row.scope),
    text: String(row.text),
    type: String(row.type),
    importance: Number(row.importance ?? 2),
    hash: String(row.hash),
    context: row.context == null ? null : String(row.context),
    sourceTurns: parseSourceTurns(row.source_turns),
    createdAt: Number(row.created_at),
    updatedAt: Number(row.updated_at),
    embedVer: row.embed_ver == null ? null : String(row.embed_ver),
  };
}

export function getKnowledge(db, id) {
  const row = db.prepare("SELECT * FROM knowledge WHERE id = ?").get(String(id));
  return row ? knowledgeRow(row) : null;
}

export function findKnowledgeByHash(db, hash) {
  const row = db.prepare("SELECT * FROM knowledge WHERE hash = ?").get(String(hash));
  return row ? knowledgeRow(row) : null;
}

/**
 * Insert one atom. Returns {inserted:false, existing} when the exact normalized
 * text already exists in the same scope, so callers never create duplicates on
 * a retried distillation run.
 */
export function insertKnowledge(db, { scope, text, context = null, maxChars = Infinity, type = "fact", importance = 2, sourceTurns = [], embedding = null, embedVer = null, now = Date.now() } = {}) {
  const clean = cleanKnowledgeText(text);
  if (!clean) return { inserted: false, empty: true };
  const hash = knowledgeHash(scope, clean);
  const existing = findKnowledgeByHash(db, hash);
  if (existing) return { inserted: false, existing };
  const id = "k_" + crypto.randomUUID();
  const ts = Number(now) || Date.now();
  const cleanType = KNOWLEDGE_TYPES.includes(String(type)) ? String(type) : "fact";
  const cleanContext = fitKnowledgeContext(clean, context, maxChars);
  db.prepare(
    "INSERT INTO knowledge (id, scope, text, context, type, importance, hash, source_turns, created_at, updated_at, embed_ver, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
  ).run(
    id,
    String(scope),
    clean,
    cleanContext || null,
    cleanType,
    Number.isInteger(Number(importance)) ? Math.min(3, Math.max(1, Number(importance))) : 2,
    hash,
    JSON.stringify(sourceTurns.map(Number).filter(Number.isInteger)),
    ts,
    ts,
    embedVer == null ? null : String(embedVer),
    encodeKnowledgeVector(embedding),
  );
  return { inserted: true, id };
}

/**
 * Rewrite one atom in place. The hash is recomputed; a rewrite that would collide
 * with a different atom is refused instead of silently merging two rows.
 */
export function updateKnowledge(db, id, options = {}) {
  const { text, maxChars = Infinity, type, importance, sourceTurns, embedding = null, embedVer = null, now = Date.now() } = options;
  const current = getKnowledge(db, id);
  if (!current) return { updated: false, missing: true };
  const clean = cleanKnowledgeText(text);
  if (!clean) return { updated: false, empty: true };
  const hash = knowledgeHash(current.scope, clean);
  const conflict = db.prepare("SELECT id FROM knowledge WHERE hash = ? AND id <> ?").get(hash, String(id));
  if (conflict) return { updated: false, conflict: String(conflict.id) };
  const ts = Number(now) || Date.now();
  const cleanType = KNOWLEDGE_TYPES.includes(String(type)) ? String(type) : current.type;
  const cleanImportance = Number.isInteger(Number(importance)) ? Math.min(3, Math.max(1, Number(importance))) : current.importance;
  // Omitted context preserves the current value; an explicit "" clears it.
  const hasContext = Object.prototype.hasOwnProperty.call(options, "context");
  const cleanContext = hasContext ? fitKnowledgeContext(clean, options.context, maxChars) : current.context;
  // Retrieval compares the embedding against the stored embedding text (text +
  // context). Rewriting either without the other leaves a semantically stale
  // vector that still ranks as if it described the new content, so a content
  // change must carry a fresh vector. Metadata-only updates may omit it.
  const contentChanged = knowledgeEmbeddingText({ text: clean, context: cleanContext })
    !== knowledgeEmbeddingText({ text: current.text, context: current.context });
  const hasEmbedding = embedding != null && Number(embedding.length) > 0;
  if (contentChanged && !hasEmbedding) {
    return { updated: false, missingEmbedding: true };
  }
  // A new embed_ver without a new vector would relabel an old vector as if it
  // belonged to the new model. Only an actual vector may move the version.
  const nextEmbedVer = hasEmbedding && embedVer != null ? String(embedVer) : current.embedVer;
  const encoded = hasEmbedding ? encodeKnowledgeVector(embedding) : null;
  db.prepare(
    "UPDATE knowledge SET text = ?, context = ?, type = ?, importance = ?, hash = ?, source_turns = ?, updated_at = ?, embed_ver = ?, embedding = COALESCE(?, embedding) WHERE id = ?",
  ).run(
    clean,
    cleanContext || null,
    cleanType,
    cleanImportance,
    hash,
    JSON.stringify((sourceTurns ?? current.sourceTurns).map(Number).filter(Number.isInteger)),
    ts,
    nextEmbedVer,
    encoded,
    String(id),
  );
  return { updated: true, oldText: current.text, oldContext: current.context, text: clean };
}

/** Hard-delete one atom; the caller records the audit row with the old text. */
export function deleteKnowledge(db, id) {
  const current = getKnowledge(db, id);
  if (!current) return { deleted: false, missing: true };
  db.prepare("DELETE FROM knowledge WHERE id = ?").run(String(id));
  return { deleted: true, oldText: current.text };
}

/**
 * Remove every derived atom whose evidence includes one of the forgotten
 * turns. memory_forget is a privacy operation, so raw-turn deletion must not
 * leave the same content retrievable through the knowledge layer. The audit row
 * keeps the old text for explainability, matching normal distillation deletes.
 * `sourceTurnTs` guards against a recycled SQLite rowid: atoms last updated
 * before that turn cannot be its evidence and are skipped (reported via
 * `onSkip`); a null timestamp disables the guard.
 */
export function forgetKnowledgeBySourceTurns(db, turnIds, { now = Date.now(), model = "manual", sourceTurnTs = null, onSkip = null } = {}) {
  const ids = new Set((Array.isArray(turnIds) ? turnIds : [turnIds]).map(Number).filter(Number.isInteger));
  if (ids.size === 0) return 0;
  const matches = [];
  for (const row of db.prepare("SELECT * FROM knowledge").all()) {
    const turns = parseSourceTurns(row.source_turns);
    if (!turns.some((id) => ids.has(id))) continue;
    // SQLite may recycle a deleted rowid. If the atom has not been touched since
    // before the current turn at that id, it cannot have been derived from it;
    // deleting it would punish an unrelated fact after a rowid reuse cycle.
    // updated_at is the load-bearing check: distillation can merge a new turn
    // into an older atom, and that merge always bumps updated_at.
    if (sourceTurnTs != null && Number(row.updated_at) < Number(sourceTurnTs)) {
      onSkip?.(row);
      continue;
    }
    matches.push(row);
  }
  if (matches.length === 0) return 0;
  db.exec("BEGIN IMMEDIATE");
  try {
    let deleted = 0;
    for (const row of matches) {
      const current = knowledgeRow(row);
      if (Number(db.prepare("DELETE FROM knowledge WHERE id = ?").run(current.id).changes) === 0) continue;
      recordKnowledgeAudit(db, {
        knowledgeId: current.id,
        op: "delete",
        oldText: current.text,
        reason: "source turn forgotten",
        model,
        ts: now,
      });
      deleted += 1;
    }
    db.exec("COMMIT");
    return deleted;
  } catch (err) {
    db.exec("ROLLBACK");
    throw err;
  }
}

export function listKnowledge(db, { scope = null, limit = 50, offset = 0 } = {}) {
  const size = Math.max(1, Math.min(500, Number(limit) || 50));
  const skip = Math.max(0, Number(offset) || 0);
  const rows = scope == null
    ? db.prepare("SELECT * FROM knowledge ORDER BY updated_at DESC, id DESC LIMIT ? OFFSET ?").all(size, skip)
    : db.prepare("SELECT * FROM knowledge WHERE scope = ? ORDER BY updated_at DESC, id DESC LIMIT ? OFFSET ?").all(String(scope), size, skip);
  return rows.map(knowledgeRow);
}

/**
 * Cosine search over the atoms of one scope. Vectors are stored normalized, so a
 * dot product is already the cosine; dim/version mismatches are skipped rather
 * than compared (a stale embedding would rank noise).
 */
export function searchKnowledge(db, { queryVec, scope = null, scopes = null, embedVer = null, k = 5 } = {}) {
  if (!queryVec || typeof queryVec.length !== "number" || queryVec.length === 0) return [];
  const topK = Math.max(0, Math.min(50, Number(k) || 0));
  if (topK === 0) return [];
  const where = ["embedding IS NOT NULL"];
  const args = [];
  // One scope for workspace distillation, or a list that includes the imported
  // global atoms (cold start) alongside the current workspace.
  // Only non-empty strings name a scope. Coercing entries through String() would
  // turn null/number entries into real queryable scopes ("null"/"123") instead
  // of letting the fail-closed check below see an empty list.
  const scopeList = Array.isArray(scopes)
    ? [...new Set(scopes.filter((value) => typeof value === "string" && value !== ""))]
    : scope == null ? null : [String(scope)];
  // An explicitly supplied list that filters down to nothing means "no scope is
  // allowed". Dropping the filter instead would search the whole corpus, i.e.
  // leak another workspace's atoms, so fail closed.
  if (Array.isArray(scopes) && scopeList.length === 0) return [];
  if (scopeList && scopeList.length > 0) {
    where.push("scope IN (" + scopeList.map(() => "?").join(",") + ")");
    args.push(...scopeList);
  }
  // Never search without a version: a stale embedding ranks noise. Read the
  // version recorded with the index when the caller does not pass one, and fail
  // closed if this database has no indexed version either.
  const embedVersion = embedVer == null ? getMeta(db, "embed_ver") : embedVer;
  if (embedVersion == null) return [];
  where.push("embed_ver = ?");
  args.push(String(embedVersion));
  const rows = db.prepare("SELECT rowid AS seq, * FROM knowledge WHERE " + where.join(" AND ")).all(...args);
  const dim = queryVec.length;
  const scored = [];
  for (const row of rows) {
    const vec = decodeKnowledgeVector(row.embedding);
    if (!vec || vec.length !== dim) continue;
    let dot = 0;
    for (let i = 0; i < dim; i += 1) dot += queryVec[i] * vec[i];
    // rowid breaks score ties by insertion order: random UUID ids would make
    // equal-score rankings (e.g. orthogonal test vectors) non-deterministic.
    scored.push({ seq: Number(row.seq), hit: { ...knowledgeRow(row), score: dot } });
  }
  scored.sort((a, b) => b.hit.score - a.hit.score || a.seq - b.seq);
  return scored.slice(0, topK).map((entry) => entry.hit);
}

/** Passage text used by the knowledge reranker. */
export function knowledgeRerankText(item) {
  return [item.type, item.context ? "context: " + item.context : "", item.text].filter(Boolean).join(" | ");
}

/**
 * Rerank a small knowledge candidate pool; model loading stays in the caller
 * through `rerank`. A failed reranker falls back to the cosine order.
 */
export async function rerankKnowledge({ query, items, limit, enabled = true, rerank, logger = null } = {}) {
  if (!Array.isArray(items)) {
    throw new TypeError("rerankKnowledge: items must be an array");
  }
  if (items.length === 0) {
    return [];
  }
  if (!enabled) {
    return items.slice(0, limit);
  }
  try {
    return await rerankCandidates({
      query,
      candidates: items,
      render: knowledgeRerankText,
      rerank,
      keep: limit,
      compareTie: (left, right) => right.score - left.score || String(left.id).localeCompare(String(right.id)),
    });
  } catch (err) {
    logger?.warn?.("memory knowledge rerank skipped: " + err.message);
    return items.slice(0, limit);
  }
}

export function recordKnowledgeAudit(db, { knowledgeId, op, oldText = null, newText = null, reason = null, model = null, ts = Date.now() }) {
  db.prepare(
    "INSERT INTO knowledge_audit (knowledge_id, op, old_text, new_text, reason, model, ts) VALUES (?, ?, ?, ?, ?, ?, ?)",
  ).run(String(knowledgeId), String(op), oldText == null ? null : String(oldText), newText == null ? null : String(newText), reason == null ? null : String(reason), model == null ? null : String(model), Number(ts) || Date.now());
}

export function listKnowledgeAudit(db, { limit = 50 } = {}) {
  const size = Math.max(1, Math.min(500, Number(limit) || 50));
  return db.prepare("SELECT * FROM knowledge_audit ORDER BY id DESC LIMIT ?").all(size).map((row) => ({
    id: Number(row.id),
    knowledgeId: String(row.knowledge_id),
    op: String(row.op),
    oldText: row.old_text == null ? null : String(row.old_text),
    newText: row.new_text == null ? null : String(row.new_text),
    reason: row.reason == null ? null : String(row.reason),
    model: row.model == null ? null : String(row.model),
    ts: Number(row.ts),
  }));
}

export function knowledgeStats(db) {
  const one = (sql) => db.prepare(sql).get();
  return {
    total: Number(one("SELECT COUNT(*) AS n FROM knowledge").n),
    byType: db.prepare("SELECT type, COUNT(*) AS n FROM knowledge GROUP BY type ORDER BY n DESC").all(),
    byScope: db.prepare("SELECT scope, COUNT(*) AS n FROM knowledge GROUP BY scope ORDER BY n DESC").all(),
    audited: Number(one("SELECT COUNT(*) AS n FROM knowledge_audit").n),
  };
}
