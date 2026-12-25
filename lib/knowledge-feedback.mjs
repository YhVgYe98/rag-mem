import { knowledgeRow } from "./knowledge.mjs";

export function recordKnowledgeLike(db, { knowledgeId, sessionId = null, source = "manual", ts = Date.now() } = {}) {
  const id = String(knowledgeId ?? "");
  if (!id) throw new TypeError("recordKnowledgeLike: knowledgeId is required");
  db.prepare("INSERT INTO knowledge_like (knowledge_id, session_id, source, ts) VALUES (?, ?, ?, ?)").run(
    id,
    sessionId == null ? null : String(sessionId),
    String(source),
    Number(ts) || Date.now(),
  );
}

export function listKnowledgeLikes(db, { knowledgeId = null, limit = 100 } = {}) {
  const size = Math.max(1, Math.min(500, Number(limit) || 100));
  const rows = knowledgeId == null
    ? db.prepare("SELECT * FROM knowledge_like ORDER BY id DESC LIMIT ?").all(size)
    : db.prepare("SELECT * FROM knowledge_like WHERE knowledge_id = ? ORDER BY id DESC LIMIT ?").all(String(knowledgeId), size);
  return rows.map((row) => ({
    id: Number(row.id),
    knowledgeId: String(row.knowledge_id),
    sessionId: row.session_id == null ? null : String(row.session_id),
    source: String(row.source),
    ts: Number(row.ts),
  }));
}

export function recordKnowledgeReview(db, {
  knowledgeId,
  sessionId = null,
  source = "manual",
  label,
  query = null,
  model = null,
  ts = Date.now(),
} = {}) {
  const id = String(knowledgeId ?? "");
  if (!id) throw new TypeError("recordKnowledgeReview: knowledgeId is required");
  db.prepare(
    "INSERT INTO knowledge_review (knowledge_id, session_id, source, label, query, model, ts) VALUES (?, ?, ?, ?, ?, ?, ?)",
  ).run(
    id,
    sessionId == null ? null : String(sessionId),
    String(source),
    String(label),
    query == null ? null : String(query).slice(0, 500),
    model == null ? null : String(model),
    Number(ts) || Date.now(),
  );
}

export function listKnowledgeReview(db, { limit = 50 } = {}) {
  const size = Math.max(1, Math.min(500, Number(limit) || 50));
  return db.prepare("SELECT * FROM knowledge_review ORDER BY id DESC LIMIT ?").all(size).map((row) => ({
    id: Number(row.id),
    knowledgeId: String(row.knowledge_id),
    sessionId: row.session_id == null ? null : String(row.session_id),
    source: String(row.source),
    label: String(row.label),
    query: row.query == null ? null : String(row.query),
    model: row.model == null ? null : String(row.model),
    ts: Number(row.ts),
  }));
}

/**
 * Weight of one like at now. Future timestamps (clock skew) count as fresh;
 * a non-positive half-life disables decay instead of dividing by zero.
 */
export function knowledgeLikeWeight(ts, now = Date.now(), halfLifeDays = 30) {
  const likedAt = Number(ts);
  const current = Number(now);
  if (!Number.isFinite(likedAt) || !Number.isFinite(current)) return 0;
  const halfLife = Number(halfLifeDays);
  if (!Number.isFinite(halfLife) || halfLife <= 0) return 1;
  const ageMs = Math.max(0, current - likedAt);
  return Math.pow(0.5, ageMs / (halfLife * 86400000));
}

/**
 * MEMORY.md-like startup selection. Rank by decayed likes; atoms without likes
 * are ordered by importance/recency and fill a cold-start block. This ranking is
 * deliberately independent of ordinary recall and the current prompt.
 */
export function startupKnowledge(db, { scopes = null, limit = 5, now = Date.now(), halfLifeDays = 30 } = {}) {
  const size = Math.max(0, Math.min(100, Math.trunc(Number(limit) || 0)));
  if (size === 0) return [];
  const scopeList = Array.isArray(scopes)
    ? [...new Set(scopes.filter((value) => typeof value === "string" && value !== ""))]
    : scopes == null ? null : [String(scopes)];
  if (Array.isArray(scopes) && scopeList.length === 0) return [];
  const args = [];
  let where = "";
  if (scopeList && scopeList.length > 0) {
    where = " WHERE scope IN (" + scopeList.map(() => "?").join(",") + ")";
    args.push(...scopeList);
  }
  const rows = db.prepare("SELECT * FROM knowledge" + where).all(...args);
  if (rows.length === 0) return [];
  const ids = new Set(rows.map((row) => String(row.id)));
  const likesByAtom = new Map();
  for (const like of db.prepare("SELECT knowledge_id, ts FROM knowledge_like").all()) {
    const id = String(like.knowledge_id);
    if (!ids.has(id)) continue;
    const list = likesByAtom.get(id) ?? [];
    list.push(Number(like.ts));
    likesByAtom.set(id, list);
  }
  const atoms = rows.map((row) => {
    const atom = knowledgeRow(row);
    const likes = likesByAtom.get(atom.id) ?? [];
    let hotness = 0;
    for (const ts of likes) hotness += knowledgeLikeWeight(ts, now, halfLifeDays);
    return { ...atom, hotness, likeCount: likes.length };
  });
  atoms.sort((left, right) => {
    if (right.hotness !== left.hotness) return right.hotness - left.hotness;
    if (right.importance !== left.importance) return right.importance - left.importance;
    if (right.createdAt !== left.createdAt) return right.createdAt - left.createdAt;
    return String(left.id).localeCompare(String(right.id));
  });
  return atoms.slice(0, size);
}
