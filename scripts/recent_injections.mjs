#!/usr/bin/env node
// Read-only audit of what the memory plugin actually injected: every
// user/message block in the dsh session logs whose source.kind is "memory".
// Answers "did recall fire, with what, and how much prompt budget did it cost"
// without opening memory.db or loading a model.
//
//   node scripts/recent_injections.mjs [--limit 20]
//
// DSH_SESSIONS overrides the session root (~/.dsh/sessions).
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";

const ROOT = process.env.DSH_SESSIONS ?? path.join(os.homedir(), ".dsh/sessions");
const SOURCE_KIND = "memory";
const TZ = "Asia/Shanghai";
const TURN_MARK = /\[turn:(\d+)\]/g;

const argv = process.argv.slice(2);
const value = (name, fallback) => {
  const hit = argv.find((a) => a.startsWith("--" + name + "="));
  if (hit) return hit.slice(name.length + 3);
  const index = argv.indexOf("--" + name);
  return index >= 0 && argv[index + 1] !== undefined ? argv[index + 1] : fallback;
};
const limit = Math.max(0, Math.trunc(Number(value("limit", 0))));

// Same convention as the capture side: chars counts code points, not UTF-16 units.
const nChars = (text) => Array.from(text).length;
const textOf = (message) => {
  if (!message || !Array.isArray(message.content)) return "";
  return message.content.filter((b) => b && b.type === "text").map((b) => b.text).join("\n");
};
const isoLocal = (ms) => (Number.isFinite(ms) ? new Date(ms).toLocaleString("sv-SE", { timeZone: TZ, hour12: false }).replace(" ", "T") + "+08:00" : "-");

/** Every session transcript under the root, in path order. */
function sessionFiles(dir, out = []) {
  let entries;
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return out;
  }
  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) sessionFiles(full, out);
    else if (entry.name === "session.v4.jsonl.zstd") out.push(full);
  }
  return out;
}

const blocks = [];
const files = sessionFiles(ROOT);
let logLines = 0;
for (const file of files) {
  let lines;
  try {
    lines = zlib.zstdDecompressSync(fs.readFileSync(file)).toString("utf8").split("\n").filter((line) => line.trim());
  } catch (err) {
    console.error("skip " + file + ": " + err.message);
    continue;
  }
  logLines += lines.length;
  let header = {};
  try {
    header = JSON.parse(lines[0]);
  } catch {
    continue;
  }
  const sessionId = header.id ?? path.basename(path.dirname(file));
  for (const line of lines.slice(1)) {
    let event;
    try {
      event = JSON.parse(line);
    } catch {
      continue;
    }
    if (event.type !== "user/message") continue;
    const msg = event.data ?? {};
    if (!msg.source || msg.source.kind !== SOURCE_KIND) continue;
    const text = textOf(msg);
    const marks = [...text.matchAll(TURN_MARK)].map((m) => Number(m[1]));
    const recorded = Array.isArray(msg.source.turns) ? msg.source.turns.map(Number) : null;
    blocks.push({
      time: isoLocal(Number(event.time)),
      ts: Number(event.time),
      session: sessionId,
      items: recorded ? recorded.length : marks.length,
      chars: nChars(text),
      form: msg.source.form ?? "-",
      turns: recorded ?? marks,
    });
  }
}

blocks.sort((a, b) => (a.ts || 0) - (b.ts || 0));
const shown = limit > 0 ? blocks.slice(-limit) : blocks;
for (const block of shown) {
  console.log(
    block.time + "  " + block.session + "  " + String(block.items).padStart(2) + " items  " +
    String(block.chars).padStart(7) + " chars  form=" + block.form + "  turns=" + (block.turns.length ? block.turns.join(",") : "-"),
  );
}

const entries = blocks.reduce((sum, block) => sum + block.items, 0);
const chars = blocks.reduce((sum, block) => sum + block.chars, 0);
console.log("");
console.log(
  "scanned " + files.length + " sessions / " + logLines + " log events: memory blocks " + blocks.length +
  ", items " + entries + ", chars " + chars +
  (limit > 0 && blocks.length > shown.length ? " (showing the last " + shown.length + ")" : ""),
);
