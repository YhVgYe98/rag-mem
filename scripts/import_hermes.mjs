// Import Hermes sessions from ~/.hermes/state.db into the raw turn table.
// Skips sessions/turns already present (existing max seq per session and active
// text-hash dedupe), so it is safe to re-run. Knowledge tables are untouched.
//
//   node scripts/import_hermes.mjs --dry-run
//   node scripts/import_hermes.mjs --apply
import { DatabaseSync } from "node:sqlite";
import { openStore, putTurn } from "../lib/store.mjs";

const HERMES_DB = process.env.HERMES_DB ?? "/home/yang/.hermes/state.db";
const MEMORY_DB = process.env.MEMORY_DB ?? "/home/yang/.dsh/storages/memory/memory.db";
const APPLY = process.argv.includes("--apply");

const textOf = (content) => {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content.filter((b) => b && b.type === "text" && typeof b.text === "string").map((b) => b.text).join("\n");
};
const toMs = (v) => {
  const n = Number(v);
  if (!Number.isFinite(n) || n <= 0) return null;
  return n > 1e12 ? Math.round(n) : Math.round(n * 1000);
};

const hermes = new DatabaseSync(HERMES_DB, { readOnly: true });
const mem = APPLY ? openStore(MEMORY_DB) : new DatabaseSync(MEMORY_DB, { readOnly: true });

const existing = new Map();
for (const row of mem.prepare("SELECT session_id, MAX(seq) m FROM turn WHERE harness = 'hermes' GROUP BY session_id").all()) {
  existing.set(String(row.session_id), Number(row.m) || 0);
}
const sessions = hermes.prepare("SELECT id, source, cwd, started_at, title FROM sessions ORDER BY started_at").all();
const counts = { sessions: 0, missingSessions: 0, turns: 0, skippedExisting: 0, skippedEmpty: 0 };
const sample = [];
if (APPLY) mem.exec("BEGIN IMMEDIATE");
try {
  for (const session of sessions) {
    const sid = String(session.id);
    const maxSeq = existing.get(sid) ?? 0;
    const msgs = hermes.prepare(
      "SELECT id, role, content, timestamp FROM messages WHERE session_id = ? AND active = 1 AND compacted = 0 AND role IN ('user', 'assistant') ORDER BY id",
    ).all(sid);
    let user = null;
    let asst = [];
    let seq = 0;
    let lastTs = null;
    let inserted = 0;
    const flush = () => {
      if (user === null) return;
      seq += 1;
      if (seq <= maxSeq) { counts.skippedExisting += 1; user = null; asst = []; return; }
      const userText = textOf(user.content).trim();
      const asstText = asst.join("\n").trim();
      if (!userText) { counts.skippedEmpty += 1; user = null; asst = []; return; }
      const text = userText + "\n\n" + asstText;
      const ts = toMs(lastTs) ?? toMs(session.started_at) ?? null;
      if (APPLY) {
        const changed = putTurn(mem, { harness: "hermes", session_id: sid, turn_key: sid + ":" + seq, seq, project: null, cwd: null, ts, user_text: userText, asst_text: asstText, text });
        inserted += changed;
        counts.turns += changed;
      } else {
        counts.turns += 1;
      }
      if (sample.length < 5) sample.push({ sid, seq, chars: text.length, user: userText.slice(0, 80), asst: asstText.slice(0, 80) });
      user = null;
      asst = [];
    };
    for (const m of msgs) {
      if (m.role === "user") {
        flush();
        user = m;
        lastTs = m.timestamp ?? session.started_at;
      } else if (user !== null) {
        const t = textOf(m.content).trim();
        if (t) asst.push(t);
        lastTs = m.timestamp ?? lastTs;
      }
    }
    flush();
    if (!existing.has(sid)) counts.missingSessions += 1;
    if (inserted > 0 || !APPLY) counts.sessions += 1;
  }
  if (APPLY) mem.exec("COMMIT");
} catch (err) {
  if (APPLY) { try { mem.exec("ROLLBACK"); } catch {} }
  throw err;
}
console.log(JSON.stringify({ apply: APPLY, ...counts }, null, 2));
for (const s of sample) console.log("sample", JSON.stringify(s));
