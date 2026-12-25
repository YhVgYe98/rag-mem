// Read-only memory panel data. Status and recents are SQL aggregates over
// memory.db. Session usage is derived directly from DSH session logs (the
// source of truth), so the v2 read path stays read-only and never writes usage.

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import { hiddenRanges, isHidden } from "./session-state.mjs";

export const PANEL_PATH = "/rag-mem/panel/api";
const DAY = 24 * 3600 * 1000;
const KNOWN_KINDS = ["decision", "fact", "procedure", "preference", "lesson"];

function nChars(value) {
  return Array.from(String(value ?? "")).length;
}

function safeNumber(value, fallback = 0) {
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

function parseJsonArray(value) {
  try {
    const parsed = JSON.parse(String(value ?? ""));
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function statSize(file) {
  try {
    return fs.statSync(file).size;
  } catch {
    return 0;
  }
}

function defaultSessionsDir() {
  return process.env.DSH_SESSIONS ?? path.join(os.homedir(), ".dsh", "sessions");
}

/** Overview: layer sizes, index coverage, L2 contents, pipeline and health. */
export function buildStatus(db, { cfg = {}, embedVer = "", now = Date.now() } = {}) {
  const currentNow = Number.isFinite(Number(now)) ? Number(now) : Date.now();
  const raw = db.prepare(
    "SELECT COUNT(*) AS turns, COUNT(DISTINCT harness || ':' || session_id) AS sessions, COALESCE(SUM(chars), 0) AS chars FROM turn WHERE state = 'active'",
  ).get();
  const sources = {};
  for (const row of db.prepare(
    "SELECT harness, COUNT(*) AS turns, COUNT(DISTINCT session_id) AS sessions FROM turn WHERE state = 'active' GROUP BY harness ORDER BY turns DESC",
  ).all()) {
    sources[String(row.harness)] = { turns: safeNumber(row.turns), sessions: safeNumber(row.sessions) };
  }

  const chunkIndex = db.prepare(
    "SELECT COUNT(*) AS total, COALESCE(SUM(CASE WHEN c.state = 'indexed' THEN 1 ELSE 0 END), 0) AS indexed, COALESCE(SUM(CASE WHEN c.state = 'pending' THEN 1 ELSE 0 END), 0) AS pendingChunks " +
    "FROM chunk c JOIN turn t ON t.id = c.turn_id WHERE t.state = 'active' AND c.state != 'rewound'",
  ).get();
  const pendingTurns = db.prepare(
    "SELECT COUNT(*) AS n FROM turn t WHERE t.state = 'active' AND (" +
    "NOT EXISTS (SELECT 1 FROM chunk c WHERE c.turn_id = t.id) OR " +
    "EXISTS (SELECT 1 FROM chunk c WHERE c.turn_id = t.id AND c.state = 'pending'))",
  ).get();
  const totalChunks = safeNumber(chunkIndex.total);
  const indexedChunks = safeNumber(chunkIndex.indexed);

  const know = db.prepare(
    "SELECT COUNT(*) AS total, " +
    "SUM(CASE WHEN superseded_by IS NOT NULL THEN 1 ELSE 0 END) AS superseded, " +
    "SUM(CASE WHEN superseded_by IS NULL AND active_until IS NOT NULL AND active_until <= ? THEN 1 ELSE 0 END) AS expired, " +
    "SUM(CASE WHEN superseded_by IS NULL AND (active_until IS NULL OR active_until > ?) THEN 1 ELSE 0 END) AS active, " +
    "SUM(CASE WHEN superseded_by IS NULL AND (active_until IS NULL OR active_until > ?) AND (embedding IS NULL OR embed_ver IS NOT ?) THEN 1 ELSE 0 END) AS missingEmbedding, " +
    "SUM(CASE WHEN core_rank IS NOT NULL AND superseded_by IS NULL AND (active_until IS NULL OR active_until > ?) THEN 1 ELSE 0 END) AS core " +
    "FROM knowledge",
  ).get(currentNow, currentNow, currentNow, String(embedVer ?? ""), currentNow);
  const byKind = {};
  for (const kind of KNOWN_KINDS) byKind[kind] = 0;
  for (const row of db.prepare(
    "SELECT kind, COUNT(*) AS n FROM knowledge WHERE superseded_by IS NULL AND (active_until IS NULL OR active_until > ?) GROUP BY kind",
  ).all(currentNow)) {
    byKind[String(row.kind ?? "fact")] = safeNumber(row.n);
  }
  const recentAdded = safeNumber(db.prepare(
    "SELECT COUNT(*) AS n FROM knowledge_audit WHERE op = 'add' AND ts >= ?",
  ).get(currentNow - 7 * DAY)?.n);

  const coreMaxItems = Math.max(0, Math.trunc(Number(cfg.coreMaxItems ?? 24) || 0));
  const coreItems = coreMaxItems > 0 ? db.prepare(
    "SELECT id, core_rank, text, kind, updated_at, active_until, superseded_by FROM knowledge " +
    "WHERE core_rank IS NOT NULL AND superseded_by IS NULL AND (active_until IS NULL OR active_until > ?) " +
    "ORDER BY core_rank ASC LIMIT ?",
  ).all(currentNow, coreMaxItems).map((row) => ({
    id: String(row.id),
    rank: safeNumber(row.core_rank),
    text: String(row.text ?? ""),
    kind: String(row.kind ?? "fact"),
    updatedAt: safeNumber(row.updated_at),
  })) : [];

  const jobs = { pending: 0, running: 0, failed: 0, done: 0 };
  for (const row of db.prepare("SELECT status, COUNT(*) AS n FROM pipeline_jobs GROUP BY status").all()) {
    if (Object.prototype.hasOwnProperty.call(jobs, row.status)) jobs[row.status] = safeNumber(row.n);
  }
  const failedRecent = safeNumber(db.prepare(
    "SELECT COUNT(*) AS n FROM pipeline_jobs WHERE status = 'failed' AND updated_at >= ?",
  ).get(currentNow - DAY)?.n);
  const lastSuccess = db.prepare(
    "SELECT MAX(updated_at) AS ts FROM pipeline_jobs WHERE status = 'done'",
  ).get()?.ts ?? null;
  const lastFailure = db.prepare(
    "SELECT kind, session_id, last_error, updated_at FROM pipeline_jobs WHERE status = 'failed' ORDER BY updated_at DESC LIMIT 1",
  ).get() ?? null;
  const pendingDistill = safeNumber(db.prepare(
    "SELECT COUNT(*) AS n FROM turn t LEFT JOIN distill_cursor d ON d.harness = t.harness AND d.session_id = t.session_id " +
    "WHERE t.state = 'active' AND (d.last_seq IS NULL OR t.seq > d.last_seq)",
  ).get()?.n);

  const meta = {};
  for (const row of db.prepare("SELECT k, v FROM meta WHERE k IN ('embed_ver', 'vec_count', 'vec_dim')").all()) meta[row.k] = row.v;
  const dbPath = typeof cfg.storageDir === "string" && cfg.storageDir ? path.join(cfg.storageDir, "memory.db") : null;
  const system = {
    embedVer: String(embedVer || meta.embed_ver || ""),
    embedModel: cfg.embedModel ?? null,
    rerankModel: cfg.rerankModel ?? null,
    vecCount: safeNumber(meta.vec_count),
    vecDim: safeNumber(meta.vec_dim),
    storageDir: cfg.storageDir ?? null,
    dbBytes: dbPath ? statSize(dbPath) : null,
  };

  const issues = [];
  if (failedRecent > 0) issues.push({ code: "failed_jobs", count: failedRecent });
  if (safeNumber(know.missingEmbedding) > 0) issues.push({ code: "missing_embeddings", count: safeNumber(know.missingEmbedding) });
  const level = failedRecent > 0 ? "error" : safeNumber(know.missingEmbedding) > 0 ? "attention"
    : (jobs.pending + jobs.running) > 0 ? "busy" : "ok";

  return {
    layers: {
      raw: {
        turns: safeNumber(raw.turns),
        sessions: safeNumber(raw.sessions),
        chars: safeNumber(raw.chars),
      },
      knowledge: {
        total: safeNumber(know.total),
        active: safeNumber(know.active),
        core: safeNumber(know.core),
        expired: safeNumber(know.expired),
        superseded: safeNumber(know.superseded),
        missingEmbedding: safeNumber(know.missingEmbedding),
        recentAdded,
        byKind,
      },
      core: {
        maxItems: coreMaxItems,
        count: coreItems.length,
        items: coreItems,
      },
    },
    index: {
      total: totalChunks,
      indexed: indexedChunks,
      pendingChunks: safeNumber(chunkIndex.pendingChunks),
      pendingTurns: safeNumber(pendingTurns.n),
      coverage: totalChunks > 0 ? indexedChunks / totalChunks : 1,
    },
    pipeline: {
      ...jobs,
      failedRecent,
      pendingDistill,
      lastSuccess: lastSuccess == null ? null : safeNumber(lastSuccess),
      lastFailure: lastFailure ? {
        kind: String(lastFailure.kind),
        sessionId: lastFailure.session_id == null ? null : String(lastFailure.session_id),
        error: lastFailure.last_error == null ? null : String(lastFailure.last_error),
        ts: safeNumber(lastFailure.updated_at),
      } : null,
    },
    sources,
    health: { level, issues },
    system,
    generatedAt: currentNow,
  };
}

function knowledgeStatus(row, now, embedVer) {
  if (!row.current_id) return "deleted";
  if (row.superseded_by != null) return "superseded";
  const activeUntil = row.active_until == null ? null : Number(row.active_until);
  if (activeUntil != null && activeUntil <= now) return "expired";
  if (!safeNumber(row.has_embedding) || row.embed_ver == null || String(row.embed_ver) !== String(embedVer ?? "")) return "pending_embed";
  return "active";
}

function emptyRecent(type, days) {
  return {
    type,
    days,
    summary: {
      knowledge: { added: 0, active: 0, pendingEmbed: 0, superseded: 0, expired: 0, deleted: 0 },
      raw: { added: 0, ready: 0, pendingIndex: 0, pendingDistill: 0, skipped: 0, rewound: 0, forgotten: 0 },
    },
    items: [],
    total: 0,
  };
}

/** Recent additions with current lifecycle/index/distill status. */
export function buildRecent(db, { embedVer = "", days = 7, type = "knowledge", limit = 50, offset = 0, now = Date.now() } = {}) {
  const currentNow = Number.isFinite(Number(now)) ? Number(now) : Date.now();
  const rangeDays = Math.max(1, Math.min(365, Math.trunc(Number(days) || 7)));
  const kind = type === "raw" ? "raw" : "knowledge";
  const max = Math.max(1, Math.min(200, Math.trunc(Number(limit) || 50)));
  const skip = Math.max(0, Math.trunc(Number(offset) || 0));
  const cutoff = currentNow - rangeDays * DAY;

  const knowledgeSummary = db.prepare(
    "SELECT COUNT(*) AS added, " +
    "SUM(CASE WHEN k.id IS NULL THEN 1 ELSE 0 END) AS deleted, " +
    "SUM(CASE WHEN k.id IS NOT NULL AND k.superseded_by IS NOT NULL THEN 1 ELSE 0 END) AS superseded, " +
    "SUM(CASE WHEN k.id IS NOT NULL AND k.superseded_by IS NULL AND k.active_until IS NOT NULL AND k.active_until <= ? THEN 1 ELSE 0 END) AS expired, " +
    "SUM(CASE WHEN k.id IS NOT NULL AND k.superseded_by IS NULL AND (k.active_until IS NULL OR k.active_until > ?) AND (k.embedding IS NULL OR k.embed_ver IS NOT ?) THEN 1 ELSE 0 END) AS pendingEmbed, " +
    "SUM(CASE WHEN k.id IS NOT NULL AND k.superseded_by IS NULL AND (k.active_until IS NULL OR k.active_until > ?) AND k.embedding IS NOT NULL AND k.embed_ver IS ? THEN 1 ELSE 0 END) AS active " +
    "FROM knowledge_audit a LEFT JOIN knowledge k ON k.id = a.knowledge_id WHERE a.op = 'add' AND a.ts >= ?",
  ).get(currentNow, currentNow, String(embedVer ?? ""), currentNow, String(embedVer ?? ""), cutoff);
  const knowledgeSummaryOut = {
    added: safeNumber(knowledgeSummary.added),
    active: safeNumber(knowledgeSummary.active),
    pendingEmbed: safeNumber(knowledgeSummary.pendingEmbed),
    superseded: safeNumber(knowledgeSummary.superseded),
    expired: safeNumber(knowledgeSummary.expired),
    deleted: safeNumber(knowledgeSummary.deleted),
  };

  const rawRows = db.prepare(
    "SELECT t.id, t.harness, t.session_id, t.project, t.cwd, t.ts, t.chars, t.state, substr(t.text, 1, 240) AS excerpt, " +
    "COALESCE((SELECT COUNT(*) FROM chunk c WHERE c.turn_id = t.id AND c.state != 'rewound'), 0) AS chunks, " +
    "COALESCE((SELECT COUNT(*) FROM chunk c WHERE c.turn_id = t.id AND c.state = 'pending'), 0) AS pending_chunks, " +
    "EXISTS(SELECT 1 FROM distill_cursor d WHERE d.harness = t.harness AND d.session_id = t.session_id AND d.last_seq >= t.seq) AS distilled " +
    "FROM turn t WHERE t.ts >= ? ORDER BY t.ts DESC, t.id DESC",
  ).all(cutoff);
  const rawSummary = { added: rawRows.length, ready: 0, pendingIndex: 0, pendingDistill: 0, skipped: 0, rewound: 0, forgotten: 0 };
  const rawItems = [];
  for (const row of rawRows) {
    let status;
    if (row.state !== "active") status = String(row.state);
    else if (safeNumber(row.chunks) === 0 || safeNumber(row.pending_chunks) > 0) status = "pending_index";
    else if (!safeNumber(row.distilled)) status = "pending_distill";
    else status = "ready";
    if (status === "ready") rawSummary.ready += 1;
    else if (status === "pending_index") rawSummary.pendingIndex += 1;
    else if (status === "pending_distill") rawSummary.pendingDistill += 1;
    else if (status === "skipped" || status === "rewound" || status === "forgotten") rawSummary[status] += 1;
    rawItems.push({
      id: safeNumber(row.id),
      harness: String(row.harness),
      sessionId: String(row.session_id),
      project: row.project == null ? null : String(row.project),
      cwd: row.cwd == null ? null : String(row.cwd),
      ts: row.ts == null ? null : safeNumber(row.ts),
      chars: safeNumber(row.chars),
      status,
      excerpt: String(row.excerpt ?? ""),
      chunks: safeNumber(row.chunks),
      pendingChunks: safeNumber(row.pending_chunks),
      distilled: !!safeNumber(row.distilled),
    });
  }

  let items = [];
  let total = 0;
  if (kind === "knowledge") {
    total = knowledgeSummaryOut.added;
    items = db.prepare(
      "SELECT a.knowledge_id AS id, a.ts AS added_ts, a.new_text AS added_text, k.id AS current_id, k.text, k.kind, k.core_rank, " +
      "k.active_until, k.superseded_by, k.embed_ver, k.source_turns, k.updated_at, (k.embedding IS NOT NULL) AS has_embedding " +
      "FROM knowledge_audit a LEFT JOIN knowledge k ON k.id = a.knowledge_id " +
      "WHERE a.op = 'add' AND a.ts >= ? ORDER BY a.ts DESC, a.id DESC LIMIT ? OFFSET ?",
    ).all(cutoff, max, skip).map((row) => {
      const status = knowledgeStatus(row, currentNow, embedVer);
      const coreRank = row.core_rank == null ? null : safeNumber(row.core_rank);
      return {
        id: String(row.id),
        ts: safeNumber(row.added_ts),
        text: String(row.text ?? row.added_text ?? ""),
        kind: row.kind == null ? null : String(row.kind),
        layer: coreRank != null ? "core" : "l1",
        coreRank,
        status,
        evidenceCount: row.current_id ? parseJsonArray(row.source_turns).length : 0,
        updatedAt: row.updated_at == null ? null : safeNumber(row.updated_at),
      };
    });
  } else {
    total = rawItems.length;
    items = rawItems.slice(skip, skip + max);
  }

  return {
    type: kind,
    days: rangeDays,
    summary: { knowledge: knowledgeSummaryOut, raw: rawSummary },
    items,
    total,
  };
}

function textOfMessage(message) {
  if (!message || !Array.isArray(message.content)) return "";
  return message.content.filter((part) => part && part.type === "text").map((part) => String(part.text ?? "")).join("\n");
}

function parseSessionFile(file) {
  let source;
  try {
    source = file.endsWith(".zstd")
      ? zlib.zstdDecompressSync(fs.readFileSync(file)).toString("utf8")
      : fs.readFileSync(file, "utf8");
  } catch (err) {
    return { file, error: err.message, events: [] };
  }
  const lines = source.split("\n").filter((line) => line.trim());
  let header = null;
  try {
    header = JSON.parse(lines[0] ?? "{}");
  } catch {
    return { file, error: "invalid-header", events: [] };
  }
  const events = [];
  for (const line of lines.slice(1)) {
    try { events.push(JSON.parse(line)); } catch {}
  }
  const ranges = hiddenRanges(events);
  const sessionId = String(header.id ?? path.basename(path.dirname(file)));
  const cwd = typeof header.cwd === "string" ? header.cwd : null;
  const out = [];
  const seenSearch = new Set();
  for (const event of events) {
    if (isHidden(event?.seq, ranges)) continue;
    if (event?.type === "user/message" && event.data?.source?.kind === "memory") {
      const sourceInfo = event.data.source;
      const l1 = Array.isArray(sourceInfo.knowledge) ? sourceInfo.knowledge.length : 0;
      const l0 = Array.isArray(sourceInfo.turns) ? sourceInfo.turns.length : 0;
      out.push({
        sessionId,
        cwd,
        ts: Number(event.time),
        kind: "recall",
        form: sourceInfo.seed === true ? "seed" : "cycle",
        l1,
        l0,
        chars: nChars(textOfMessage(event.data)),
      });
      continue;
    }
    if (event?.type === "tool/ptc-dispatch" && event.data?.name === "memory_search") {
      const key = "ptc:" + String(event.data.subCallId ?? event.data.rootCallId ?? event.seq);
      if (!seenSearch.has(key)) {
        seenSearch.add(key);
        out.push({ sessionId, cwd, ts: Number(event.time), kind: "search", form: "manual", l1: 0, l0: 0, chars: 0 });
      }
      continue;
    }
    if (event?.type === "tool/call" && event.data?.name === "memory_search") {
      const key = "call:" + String(event.data.callId ?? event.seq);
      if (!seenSearch.has(key)) {
        seenSearch.add(key);
        out.push({ sessionId, cwd, ts: Number(event.time), kind: "search", form: "manual", l1: 0, l0: 0, chars: 0 });
      }
    }
  }
  return {
    file,
    sessionId,
    cwd,
    createdAt: Number(header.createdAt) || null,
    events: out.filter((event) => Number.isFinite(event.ts)),
  };
}

function sessionFiles(dir) {
  const files = [];
  let entries;
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return files;
  }
  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) files.push(...sessionFiles(full));
    else if (entry.isFile() && (entry.name === "session.v4.jsonl.zstd" || entry.name === "session.v4.jsonl")) files.push(full);
  }
  return files;
}

function dateKey(ms, timeZone) {
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone: timeZone || "Asia/Shanghai",
    year: "numeric", month: "2-digit", day: "2-digit",
  }).formatToParts(new Date(ms));
  const get = (type) => parts.find((part) => part.type === type)?.value ?? "";
  return get("year") + "-" + get("month") + "-" + get("day");
}

function monthKey(ms, timeZone) {
  return dateKey(ms, timeZone).slice(0, 7);
}

/** Read session logs for memory injections and explicit memory_search calls. */
export function createUsageReader({ sessionsDir = defaultSessionsDir(), cache = new Map() } = {}) {
  const dir = path.resolve(sessionsDir || defaultSessionsDir());
  return {
    sessionsDir: dir,
    collect({ days = 30, search = "", sort = "recent", limit = 50, offset = 0, now = Date.now(), timeZone = "Asia/Shanghai" } = {}) {
      const currentNow = Number.isFinite(Number(now)) ? Number(now) : Date.now();
      const rangeDays = Math.max(0, Math.min(3650, Math.trunc(Number(days) || 0)));
      const max = Math.max(1, Math.min(200, Math.trunc(Number(limit) || 50)));
      const skip = Math.max(0, Math.trunc(Number(offset) || 0));
      const files = sessionFiles(dir);
      const available = files.length > 0 || (() => { try { return fs.statSync(dir).isDirectory(); } catch { return false; } })();
      const records = [];
      for (const file of files) {
        let stat;
        try { stat = fs.statSync(file); } catch { continue; }
        const cached = cache.get(file);
        if (cached && cached.mtimeMs === stat.mtimeMs && cached.size === stat.size) {
          records.push(cached.record);
          continue;
        }
        const record = parseSessionFile(file);
        cache.set(file, { mtimeMs: stat.mtimeMs, size: stat.size, record });
        records.push(record);
      }
      const all = [];
      for (const record of records) {
        for (const event of record.events ?? []) all.push(event);
      }
      const cutoff = rangeDays > 0 ? currentNow - rangeDays * DAY : -Infinity;
      const events = all.filter((event) => event.ts >= cutoff && event.ts <= currentNow + 60_000);
      const totals = { sessions: 0, recalls: 0, searches: 0, l1: 0, l0: 0, recallItems: 0, recallChars: 0 };
      const sessionIds = new Set();
      for (const event of events) {
        sessionIds.add(event.sessionId);
        if (event.kind === "recall") {
          totals.recalls += 1;
          totals.l1 += event.l1;
          totals.l0 += event.l0;
          totals.recallItems += event.l1 + event.l0;
          totals.recallChars += event.chars;
        } else if (event.kind === "search") totals.searches += 1;
      }
      totals.sessions = sessionIds.size;

      const buckets = new Map();
      let trendKeys;
      if (rangeDays > 0) {
        trendKeys = [];
        for (let i = rangeDays - 1; i >= 0; i -= 1) trendKeys.push(dateKey(currentNow - i * DAY, timeZone));
      } else {
        const months = [...new Set(events.map((event) => monthKey(event.ts, timeZone)))].sort();
        trendKeys = months;
      }
      for (const key of trendKeys) buckets.set(key, { key, recalls: 0, searches: 0, l1: 0, l0: 0, chars: 0 });
      for (const event of events) {
        const key = rangeDays > 0 ? dateKey(event.ts, timeZone) : monthKey(event.ts, timeZone);
        let bucket = buckets.get(key);
        if (!bucket && rangeDays > 0) bucket = buckets.get(trendKeys[0]);
        if (!bucket) continue;
        if (event.kind === "recall") {
          bucket.recalls += 1;
          bucket.l1 += event.l1;
          bucket.l0 += event.l0;
          bucket.chars += event.chars;
        } else if (event.kind === "search") bucket.searches += 1;
      }
      const trend = [...buckets.values()];

      const query = String(search ?? "").trim().toLowerCase();
      const grouped = new Map();
      for (const event of events) {
        if (query && !String(event.sessionId).toLowerCase().includes(query) && !String(event.cwd ?? "").toLowerCase().includes(query)) continue;
        let row = grouped.get(event.sessionId);
        if (!row) {
          row = { sessionId: event.sessionId, cwd: event.cwd ?? null, project: event.cwd ? path.basename(event.cwd) : null, lastUsed: 0, recalls: 0, searches: 0, l1: 0, l0: 0, chars: 0 };
          grouped.set(event.sessionId, row);
        }
        row.lastUsed = Math.max(row.lastUsed, event.ts || 0);
        if (event.kind === "recall") {
          row.recalls += 1;
          row.l1 += event.l1;
          row.l0 += event.l0;
          row.chars += event.chars;
        } else if (event.kind === "search") row.searches += 1;
      }
      const rows = [...grouped.values()];
      const sorters = {
        recent: (a, b) => b.lastUsed - a.lastUsed || a.sessionId.localeCompare(b.sessionId),
        recalls: (a, b) => b.recalls - a.recalls || b.lastUsed - a.lastUsed,
        searches: (a, b) => b.searches - a.searches || b.lastUsed - a.lastUsed,
        items: (a, b) => (b.l1 + b.l0) - (a.l1 + a.l0) || b.lastUsed - a.lastUsed,
      };
      rows.sort(sorters[sort] ?? sorters.recent);
      return {
        available,
        sessionsDir: dir,
        scannedAt: currentNow,
        periodDays: rangeDays,
        totals,
        trend,
        sessions: rows.slice(skip, skip + max),
        sessionsTotal: rows.length,
      };
    },
  };
}

function queryNumber(query, name, fallback) {
  const raw = query?.get?.(name);
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

/** Dispatch through the panel's read-only views. */
export function panelPayload(db, {
  query = new URLSearchParams(),
  cfg = {},
  embedVer = "",
  usageReader = null,
  sessionsDir = null,
  now = Date.now(),
} = {}) {
  const currentNow = Number.isFinite(Number(now)) ? Number(now) : Date.now();
  const view = String(query?.get?.("view") ?? "status");
  if (view === "status") {
    return { view, generatedAt: currentNow, status: buildStatus(db, { cfg, embedVer, now: currentNow }) };
  }
  if (view === "recent") {
    const recent = buildRecent(db, {
      embedVer,
      days: queryNumber(query, "days", 7),
      type: String(query?.get?.("type") ?? "knowledge"),
      limit: queryNumber(query, "limit", 50),
      offset: queryNumber(query, "offset", 0),
      now: currentNow,
    });
    return { view, generatedAt: currentNow, recent };
  }
  if (view === "usage") {
    const reader = usageReader ?? createUsageReader({ sessionsDir: sessionsDir ?? defaultSessionsDir() });
    const usage = reader.collect({
      days: queryNumber(query, "days", 30),
      search: String(query?.get?.("search") ?? ""),
      sort: String(query?.get?.("sort") ?? "recent"),
      limit: queryNumber(query, "limit", 50),
      offset: queryNumber(query, "offset", 0),
      now: currentNow,
    });
    return { view, generatedAt: currentNow, usage };
  }
  const error = new Error("unknown view: " + view);
  error.statusCode = 400;
  throw error;
}

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" },
  });
}

/** Register the read-only panel API on the optional Web server service. */
export function registerPanelRoute(ctx, { db, cfg = {}, embedVer = "", usageReader = null, sessionsDir = null, now = () => Date.now() } = {}) {
  if (typeof ctx?.inject !== "function") return () => {};
  ctx.inject(["webServer"], (host) => {
    const effect = typeof host.effect === "function" ? host.effect.bind(host) : ctx.effect?.bind(ctx);
    if (typeof effect !== "function") return;
    effect(() => host.webServer.register({
      kind: "exact",
      path: PANEL_PATH,
      resource: async (request) => {
        try {
          const url = new URL(request.url, "http://localhost");
          const payload = panelPayload(db, {
            query: url.searchParams,
            cfg,
            embedVer,
            usageReader,
            sessionsDir,
            now: now(),
          });
          return jsonResponse(payload);
        } catch (err) {
          const status = Number(err?.statusCode) === 400 ? 400 : 500;
          return jsonResponse({ error: status === 400 ? "bad_request" : "internal_error", message: String(err?.message ?? err) }, status);
        }
      },
    }), "rag-mem: panel route");
  });
  return () => {};
}

export { KNOWN_KINDS };
