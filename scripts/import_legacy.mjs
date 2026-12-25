// One-off import of pi / opencode / dsh history into the rag-mem turn table.
// Deliberately not reusable: no flags, no abstractions, one run and done.
//
//   nice -n 15 node scripts/import_legacy.mjs
//
// One row = one user message + the assistant reply that follows it, read straight
// from the harness's own session files (pi v3 JSONL, opencode.db, dsh v4 JSONL).
// text = user_text + "\n\n" + asst_text, untruncated.
// Insert is INSERT OR IGNORE, so re-running the script is a no-op.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import crypto from "node:crypto";
import { DatabaseSync } from "node:sqlite";
import { openStore } from "../lib/store.mjs";

const home = os.homedir();
const DB_PATH = path.join(process.env.MEMORY_DIR || path.join(home, ".dsh/storages/memory"), "memory.db");
const PI_ROOT = process.env.PI_SESSIONS_DIR || path.join(home, ".pi/agent/sessions");
const OC_DB = process.env.OPENCODE_DB || path.join(home, ".local/share/opencode/opencode.db");
const DSH_ROOT = process.env.DSH_SESSIONS_DIR || path.join(home, ".dsh/sessions");

const sha1 = (s) => crypto.createHash("sha1").update(s).digest("hex");
// Column chars describes the stored text, so count code points (same convention
// as Python len()) rather than UTF-16 units.
const nChars = (s) => Array.from(s).length;
// pi/dsh name a workspace by its cwd: /home/yang-work -> --home-yang-work--
const workspaceTag = (cwd) => "--" + String(cwd).split("/").filter(Boolean).join("-") + "--";
const toMs = (v) => {
  if (typeof v === "number" && Number.isFinite(v)) return v;
  if (typeof v === "string") {
    const ms = Date.parse(v);
    return Number.isFinite(ms) ? ms : null;
  }
  return null;
};
const textBlocks = (content) => {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  const out = [];
  for (const b of content) if (b && b.type === "text" && typeof b.text === "string") out.push(b.text);
  return out.join("\n");
};

fs.mkdirSync(path.dirname(DB_PATH), { recursive: true });
// Use the same store opener as the plugin: schema migrations and busy_timeout
// are required before a one-shot import touches the live database.
const db = openStore(DB_PATH);

const insertTurn = db.prepare(
  "INSERT OR IGNORE INTO turn (harness, session_id, turn_key, seq, project, cwd, ts, user_text, asst_text, text, chars, hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
);
const findTurnHash = db.prepare("SELECT 1 FROM turn WHERE hash = ? LIMIT 1");
// seq is the 1-based order of the turn inside its session.
function put(harness, sessionId, turnKey, seq, project, cwd, ts, userText, asstText) {
  const text = userText + "\n\n" + asstText;
  const hash = sha1(text);
  // Fork copies and repeated imports produce identical turn text under new
  // session ids. Keep the first stored copy; the raw harness logs stay intact.
  if (findTurnHash.get(hash)) return 0;
  const changes = insertTurn.run(
    harness, sessionId, String(turnKey), seq, project ?? null, cwd ?? null, ts ?? null,
    userText, asstText, text, nChars(text), hash,
  ).changes;
  return Number(changes);
}

const started = Date.now();
db.exec("BEGIN IMMEDIATE");
const counts = { pi: 0, opencode: 0, dsh: 0 };

// ---------------------------------------------------------------- pi
// Source: <root>/<workspace>/**.jsonl, pi v3 session transcripts, one JSON object
// per line. Every file under the root is read, including the nested subagent run
// transcripts (<workspace>/<date>_<sid>/<uuid>/run-0/session.jsonl), so the
// subagent conversations are in here too. The 119 files in
// <workspace>/subagent-artifacts/ are pi v1 async-artifact logs (recordType/runId,
// no session header) and are skipped: no session id, and their content is already
// covered by the run-0 transcripts.
//   header   {type:"session", id, cwd, timestamp}
//   message  {type:"message", id, timestamp, message:{role, content, timestamp}}
// Conversation lives in role=user / role=assistant messages; content is a block
// list and only type="text" blocks are kept (thinking / toolCall / image blocks
// and the toolResult / system roles are dropped, so tool output never enters
// text). Each user message opens a turn and every assistant message up to the next
// user message appends to it, joined with two newlines; nothing is truncated or
// whitespace-cleaned. Turn key = the user message event id, ts = message.timestamp
// (epoch ms, per turn - event timestamp as fallback).
{
  const t0 = Date.now();
  const files = [];
  const walk = (dir) => {
    for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
      const p = path.join(dir, e.name);
      if (e.isDirectory()) walk(p);
      else if (e.name.endsWith(".jsonl")) files.push(p);
    }
  };
  walk(PI_ROOT);
  files.sort();
  let sessions = 0;
  for (const file of files) {
    const lines = fs.readFileSync(file, "utf8").split("\n");
    let header = {};
    try { header = JSON.parse(lines.find((l) => l.trim()) || "{}"); } catch { continue; }
    if (header.type !== "session" || !header.id) continue;
    sessions += 1;
    const project = path.relative(PI_ROOT, file).split("/")[0];
    const turns = [];
    const seen = new Set();
    let cur = null;
    for (const line of lines) {
      if (!line.trim()) continue;
      let o;
      try { o = JSON.parse(line); } catch { continue; }
      if (o.type !== "message" || !o.message) continue;
      const m = o.message;
      if (m.role === "user") {
        if (o.id && seen.has(o.id)) continue;
        if (o.id) seen.add(o.id);
        cur = { key: o.id || "turn-" + (turns.length + 1), ts: toMs(m.timestamp) ?? toMs(o.timestamp), user: textBlocks(m.content).trim(), asst: [] };
        turns.push(cur);
      } else if (m.role === "assistant" && cur) {
        const body = textBlocks(m.content).trim();
        if (body) cur.asst.push(body);
      }
    }
    let seq = 0;
    for (const t of turns) {
      const asst = t.asst.join("\n\n");
      if (!t.user && !asst) continue;
      seq += 1;
      counts.pi += put("pi", header.id, t.key, seq, project, header.cwd ?? null, t.ts, t.user, asst);
    }
  }
  console.log("pi: " + counts.pi + " turns from " + sessions + " sessions (" + files.length + " jsonl files) in " + ((Date.now() - t0) / 1000).toFixed(1) + "s");
}

// ---------------------------------------------------------------- opencode
// Source: opencode.db opened read-only. message.data.role is user|assistant and
// the body lives in part.data.text for part.data.type=text (reasoning/tool parts
// skipped). Turn key = user message id, ts = its time_created (epoch ms).
// project: the session table only has project_id + directory, no project name, so
// the workspace tag is derived from directory the same way pi/dsh name theirs.
{
  const t0 = Date.now();
  const oc = new DatabaseSync(OC_DB, { readOnly: true });
  const sessions = oc.prepare("SELECT id, directory FROM session ORDER BY time_created, id").all();
  const msgStmt = oc.prepare("SELECT id, time_created, json_extract(data,'$.role') AS role FROM message WHERE session_id = ? ORDER BY time_created, id");
  const partStmt = oc.prepare("SELECT message_id, data FROM part WHERE session_id = ? AND json_extract(data,'$.type') = 'text' ORDER BY time_created, id");
  for (const s of sessions) {
    const texts = new Map();
    for (const part of partStmt.all(s.id)) {
      let d;
      try { d = JSON.parse(part.data); } catch { continue; }
      if (!d || typeof d.text !== "string" || !d.text) continue;
      const cur = texts.get(part.message_id);
      if (cur) cur.push(d.text); else texts.set(part.message_id, [d.text]);
    }
    const project = s.directory ? workspaceTag(s.directory) : null;
    const turns = [];
    let cur = null;
    for (const m of msgStmt.all(s.id)) {
      const body = (texts.get(m.id) || []).join("\n");
      if (m.role === "user") {
        if (cur) turns.push(cur);
        cur = { key: m.id, ts: m.time_created, user: body, asst: [] };
      } else if (m.role === "assistant" && cur && body) {
        cur.asst.push(body);
      }
    }
    if (cur) turns.push(cur);
    let seq = 0;
    for (const t of turns) {
      const asst = t.asst.join("\n\n");
      if (!t.user && !asst) continue;
      seq += 1;
      counts.opencode += put("opencode", s.id, t.key, seq, project, s.directory ?? null, t.ts, t.user, asst);
    }
  }
  oc.close();
  console.log("opencode: " + counts.opencode + " turns from " + sessions.length + " sessions in " + ((Date.now() - t0) / 1000).toFixed(1) + "s");
}

// ---------------------------------------------------------------- dsh
// Source: <root>/<workspace>/<session-id>/session.v4.jsonl.zstd, zstd-compressed
// JSONL. The first line (type=session) carries id/cwd; every later line is
// {type, seq, time, data}. Turns are cut on user/message events whose
// data.source.kind is conversational ({user, agent-message}): dsh also writes
// runtime-context / time-context / skill-catalog / system-reminder / ... with role
// user, which would otherwise split a real turn. The assistant side is every
// assistant/message up to the next user message, text blocks only (reasoning and
// tool-call blocks skipped). Turn key = user message id.
// Two dsh-only rules apply:
//   subagent  sessions whose header.origin is "subagent" are delegated runs of a
//             parent session, not the user's own history: skip the whole file.
//   rewind    dsh does not truncate its log. A rewind appends a user/message
//             marker (source.kind === "dsh-rewind") carrying
//             surfaceOp={op:"replace", startSeq, endSeq}, which shadows every
//             surface event between those seqs; those messages are no longer in
//             the model's view and must not be imported. The user's re-sent copy
//             arrives as a new message id and stays. Compaction also replaces
//             surface ranges but only for system/message, so it is not matched.
{
  const t0 = Date.now();
  const CONVERSATIONAL = new Set(["user", "agent-message"]);
  let files = 0;
  let subagents = 0;
  for (const ws of fs.readdirSync(DSH_ROOT).sort()) {
    const wsDir = path.join(DSH_ROOT, ws);
    if (!fs.statSync(wsDir).isDirectory()) continue;
    for (const sid of fs.readdirSync(wsDir).sort()) {
      const file = path.join(wsDir, sid, "session.v4.jsonl.zstd");
      if (!fs.existsSync(file)) continue;
      const objs = zlib.zstdDecompressSync(fs.readFileSync(file)).toString("utf8")
        .split("\n").filter((line) => line.trim())
        .map((line) => { try { return JSON.parse(line); } catch { return null; } })
        .filter(Boolean);
      const header = objs[0] && objs[0].type === "session" ? objs[0] : {};
      if (header.origin === "subagent") {
        subagents += 1;
        continue;
      }
      const sessionId = header.id ?? sid;
      const events = objs.slice(1);
      // Collect the shadowed seq ranges first: the rewind marker sits at the end of
      // the range it kills, so a single pass over the events could not know yet
      // that earlier messages are dead.
      const shadowed = [];
      for (const o of events) {
        const msg = o.data ?? {};
        if (o.type !== "user/message" || (msg.source || {}).kind !== "dsh-rewind") continue;
        const op = o.surfaceOp;
        if (op && op.op === "replace" && Number.isInteger(op.startSeq) && Number.isInteger(op.endSeq)) shadowed.push([op.startSeq, op.endSeq]);
      }
      const isShadowed = (seq) => shadowed.some(([start, end]) => seq >= start && seq <= end);
      const turns = [];
      const seenUser = new Set();
      const seenAsst = new Set();
      let cur = null;
      for (const o of events) {
        const d = o.data || {};
        if (o.type === "user/message") {
          // user/message data is the message itself; assistant/message wraps it in .message
          const msg = d.message && typeof d.message === "object" ? d.message : d;
          const kind = (msg.source || {}).kind;
          if (!CONVERSATIONAL.has(kind)) continue;
          if (msg.id && seenUser.has(msg.id)) continue;
          if (msg.id) seenUser.add(msg.id);
          // A shadowed turn is dead: close the open turn so a stray reply cannot
          // leak into the previous one, and do not import the user message.
          if (isShadowed(o.seq)) {
            cur = null;
            continue;
          }
          const user = textBlocks(msg.content).trim();
          if (!user) continue;
          cur = { key: msg.id || "turn-" + (turns.length + 1), user, asst: [], ts: o.time };
          turns.push(cur);
        } else if (o.type === "assistant/message") {
          const msg = d.message && typeof d.message === "object" ? d.message : d;
          if (msg.id && seenAsst.has(msg.id)) continue;
          if (msg.id) seenAsst.add(msg.id);
          if (isShadowed(o.seq)) continue;
          const body = textBlocks(msg.content).trim();
          if (cur && body) cur.asst.push(body);
        }
      }
      let seq = 0;
      for (const t of turns) {
        const asst = t.asst.join("\n\n");
        if (!t.user && !asst) continue;
        seq += 1;
        counts.dsh += put("dsh", sessionId, t.key, seq, ws, header.cwd ?? null, t.ts, t.user, asst);
      }
      files += 1;
    }
  }
  console.log("dsh: " + counts.dsh + " turns from " + files + " session files (" + subagents + " subagent sessions skipped) in " + ((Date.now() - t0) / 1000).toFixed(1) + "s");
}

db.exec("COMMIT");
// Fold the WAL back into memory.db so the reported file size is the real one.
db.exec("PRAGMA wal_checkpoint(TRUNCATE)");

// ---------------------------------------------------------------- report
const iso = (ms) => (ms == null ? "-" : new Date(ms).toLocaleString("sv-SE", { timeZone: "Asia/Shanghai" }) + " +08");
console.log("");
console.log("harness     turns  sessions       chars  earliest  ..  latest");
let totalRows = 0;
let totalChars = 0;
for (const h of ["pi", "opencode", "dsh"]) {
  const r = db.prepare(
    "SELECT count(*) AS rows, count(DISTINCT session_id) AS sessions, coalesce(sum(chars),0) AS chars, min(ts) AS lo, max(ts) AS hi FROM turn WHERE harness = ?",
  ).get(h);
  totalRows += Number(r.rows);
  totalChars += Number(r.chars);
  console.log(
    h.padEnd(11), String(r.rows).padStart(6), String(r.sessions).padStart(9), String(r.chars).padStart(12),
    "  " + iso(r.lo) + "  ..  " + iso(r.hi),
  );
}
console.log("".padEnd(11), String(totalRows).padStart(6), "                    ", String(totalChars).padStart(12), " chars total");
const size = fs.statSync(DB_PATH).size;
console.log("db: " + DB_PATH + "  " + (size / 1048576).toFixed(1) + " MiB");
console.log("elapsed: " + ((Date.now() - started) / 1000).toFixed(1) + "s");
db.close();
