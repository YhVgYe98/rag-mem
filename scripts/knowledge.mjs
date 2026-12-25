#!/usr/bin/env node
// Inspect the distilled knowledge layer without starting dsh.
//
// Usage:
//   node scripts/knowledge.mjs stats [--storage DIR]
//   node scripts/knowledge.mjs list [--scope S] [--limit N] [--offset N]
//   node scripts/knowledge.mjs show <id>
//   node scripts/knowledge.mjs audit [--limit N]
//   node scripts/knowledge.mjs export [--scope S]
import os from "node:os";
import path from "node:path";
import { openStore } from "../lib/store.mjs";
import { getKnowledge, knowledgeStats, listKnowledge, listKnowledgeAudit } from "../lib/knowledge.mjs";

const argv = process.argv.slice(2);
const command = argv[0] ?? "stats";

function option(name, fallback = null) {
  const index = argv.indexOf("--" + name);
  return index >= 0 && argv[index + 1] ? argv[index + 1] : fallback;
}

function positional(after) {
  const index = argv.indexOf(after);
  return index >= 0 ? argv[index + 1] ?? null : null;
}

function readKnowledge({ scope = null, limit = 50, offset = 0 } = {}) {
  const wanted = Math.max(0, Number(limit) || 0);
  const rows = [];
  let skip = Math.max(0, Number(offset) || 0);
  while (rows.length < wanted) {
    const pageSize = Math.min(500, wanted - rows.length);
    const page = listKnowledge(db, { scope, limit: pageSize, offset: skip });
    rows.push(...page);
    if (page.length < pageSize) break;
    skip += page.length;
  }
  return rows;
}

function printHelp() {
  console.log([
    "rag-mem knowledge inspector",
    "",
    "  node scripts/knowledge.mjs stats                counts by type/scope plus audit size",
    "  node scripts/knowledge.mjs list [--scope S] [--limit N] [--offset N]",
    "  node scripts/knowledge.mjs show <id>            one atom with provenance",
    "  node scripts/knowledge.mjs audit [--limit N]    newest mutations first",
    "  node scripts/knowledge.mjs export [--scope S]   JSON lines, one atom per line",
    "",
    "  --storage DIR   memory directory (default ~/.dsh/storages/memory)",
  ].join("\n"));
}

if (command === "help" || command === "--help" || command === "-h") {
  printHelp();
  process.exit(0);
}

const storageDir = option("storage", process.env.MEMORY_DIR || path.join(os.homedir(), ".dsh/storages/memory"));
const db = openStore(path.join(storageDir, "memory.db"));

try {
  if (command === "stats") {
    const stats = knowledgeStats(db);
    console.log("knowledge atoms: " + stats.total + "  (audit rows: " + stats.audited + ")");
    if (stats.byScope.length > 0) {
      console.log("\nby scope:");
      for (const row of stats.byScope) console.log("  " + row.scope + "  " + row.n);
    }
    if (stats.byType.length > 0) {
      console.log("\nby type:");
      for (const row of stats.byType) console.log("  " + row.type + "  " + row.n);
    }
    const cursors = db.prepare("SELECT session_id, last_seq FROM distill_cursor ORDER BY updated_at DESC LIMIT 10").all();
    if (cursors.length > 0) {
      console.log("\nlast distilled sessions:");
      for (const row of cursors) console.log("  " + row.session_id + "  seq " + row.last_seq);
    }
  } else if (command === "list") {
    const rows = readKnowledge({ scope: option("scope"), limit: Number(option("limit", "50")), offset: Number(option("offset", "0")) });
    for (const row of rows) {
      console.log(row.id + "  [" + row.type + "]" + (row.context ? "  context=" + row.context : "") + "  " + row.text);
      console.log("    scope=" + row.scope + "  updated=" + new Date(row.updatedAt).toISOString() + "  turns=" + JSON.stringify(row.sourceTurns));
    }
    console.log("\n" + rows.length + " atom(s)");
  } else if (command === "show") {
    const id = positional("show");
    if (!id) {
      console.error("usage: node scripts/knowledge.mjs show <id>");
      process.exitCode = 2;
    } else {
      const row = getKnowledge(db, id);
      if (!row) {
        console.error("no atom with id " + id);
        process.exitCode = 1;
      } else {
        console.log(JSON.stringify(row, null, 2));
        const audit = db.prepare("SELECT * FROM knowledge_audit WHERE knowledge_id = ? ORDER BY id DESC").all(id);
        if (audit.length > 0) {
          console.log("\naudit:");
          for (const entry of audit) console.log("  " + entry.op + "  " + new Date(Number(entry.ts)).toISOString() + (entry.reason ? "  reason=" + entry.reason : ""));
        }
      }
    }
  } else if (command === "audit") {
    const rows = listKnowledgeAudit(db, { limit: Number(option("limit", "50")) });
    for (const row of rows) {
      console.log("[" + new Date(row.ts).toISOString() + "] " + row.op + " " + row.knowledgeId + (row.reason ? "  reason=" + row.reason : ""));
      if (row.oldText) console.log("    old: " + row.oldText);
      if (row.newText) console.log("    new: " + row.newText);
    }
    console.log("\n" + rows.length + " audit row(s)");
  } else if (command === "export") {
    const rows = readKnowledge({ scope: option("scope"), limit: Infinity });
    for (const row of rows) console.log(JSON.stringify(row));
  } else {
    console.error("unknown command: " + command);
    printHelp();
    process.exitCode = 2;
  }
} finally {
  db.close();
}
