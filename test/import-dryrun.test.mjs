import test from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { DatabaseSync } from "node:sqlite";
import { openStore } from "../lib/store.mjs";

// scripts/import_hindsight.mjs --dry-run must fetch and parse only; it used to
// open its target store read-write, which created the DB/WAL and ran schema
// migrations. These cases run the real script against a local fake Hindsight
// server and assert the storage directory is left untouched.

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const SCRIPT = path.join(ROOT, "scripts", "import_hindsight.mjs");
const BANK_PATH = "/v1/default/banks/dsh";

const PAGE_CONTENT = [
  "## Scope",
  "This bank is shared by several projects.",
  "- Decision: dsh-memory keeps the raw history in SQLite.",
].join("\n");

const DSH_DOCUMENT = [
  JSON.stringify({ role: "user", content: "first question", timestamp: "2026-11-18T10:00:01Z" }),
  JSON.stringify({ role: "assistant", content: "first answer", timestamp: "2026-11-18T10:00:03Z" }),
  JSON.stringify({ role: "user", content: "second question", timestamp: "2026-11-18T10:01:00Z" }),
  JSON.stringify({ role: "assistant", content: "second answer", timestamp: "2026-11-18T10:01:02Z" }),
].join("\n");

const DOCUMENT_META = { source: "chat", platform: "dsh", session_id: "s1", chat_name: "demo" };

// Minimal Hindsight API: the dry-run path fetches the mental-model list plus
// each page, then the document list plus the detail of conversational documents.
function startServer(t) {
  const server = http.createServer((req, res) => {
    const { pathname } = new URL(req.url, "http://127.0.0.1");
    const send = (body) => {
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify(body));
    };
    if (pathname === BANK_PATH + "/mental-models") return send({ items: [{ id: "mm1", name: "Key decisions" }] });
    if (pathname === BANK_PATH + "/mental-models/mm1") return send({ name: "Key decisions", content: PAGE_CONTENT });
    if (pathname === BANK_PATH + "/documents") {
      return send({
        items: [
          { id: "doc1", document_metadata: DOCUMENT_META },
          { id: "doc2", document_metadata: { source: "note" } },
        ],
        total: 2,
      });
    }
    if (pathname === BANK_PATH + "/documents/doc1") return send({ id: "doc1", document_metadata: DOCUMENT_META, original_text: DSH_DOCUMENT });
    res.statusCode = 404;
    res.end("not found");
  });
  t.after(() => {
    server.closeAllConnections?.();
    server.close();
  });
  return new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve(server)));
}

async function runDryRun(apiUrl, storage) {
  const child = spawn(process.execPath, [SCRIPT, "--dry-run", "--api-url", apiUrl, "--storage", storage], {
    cwd: ROOT,
    env: { ...process.env },
  });
  let stdout = "";
  let stderr = "";
  child.stdout.on("data", (chunk) => { stdout += chunk; });
  child.stderr.on("data", (chunk) => { stderr += chunk; });
  const status = await new Promise((resolve) => child.on("close", resolve));
  return { status, stdout, stderr };
}

function summaryOf(stdout) {
  const start = stdout.lastIndexOf('{\n  "knowledge"');
  assert.ok(start >= 0, "dry-run summary JSON missing from stdout:\n" + stdout);
  return JSON.parse(stdout.slice(start));
}

test("import_hindsight --dry-run writes nothing into an empty storage dir", async (t) => {
  const server = await startServer(t);
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-import-dry-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const storage = path.join(dir, "memory");

  const result = await runDryRun("http://127.0.0.1:" + server.address().port, storage);
  assert.equal(result.status, 0, result.stderr);
  assert.equal(fs.existsSync(storage), false, "dry run created the storage dir");
  const summary = summaryOf(result.stdout);
  assert.equal(summary.knowledge.pages, 1);
  assert.ok(summary.knowledge.atoms >= 1);
  assert.equal(summary.knowledge.inserted, 0);
  assert.equal(summary.knowledge.duplicates, 0);
  assert.equal(summary.conversations.documents, 2);
  assert.equal(summary.conversations.candidates, 1);
  assert.equal(summary.conversations.sessions, 1);
  assert.equal(summary.conversations.turns, 2);
  assert.equal(summary.conversations.duplicates, 0);
});

test("import_hindsight --dry-run opens an existing store read-only", async (t) => {
  const server = await startServer(t);
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-import-dry-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const storage = path.join(dir, "memory");
  fs.mkdirSync(storage);
  const dbPath = path.join(storage, "memory.db");
  const db = openStore(dbPath);
  // The legacy index is the cheapest visible marker of a schema migration.
  db.exec("DROP INDEX IF EXISTS turn_hash_active");
  db.exec("CREATE UNIQUE INDEX turn_hash_unique ON turn(hash)");
  db.close();
  const before = fs.statSync(dbPath);

  const result = await runDryRun("http://127.0.0.1:" + server.address().port, storage);
  assert.equal(result.status, 0, result.stderr);
  const summary = summaryOf(result.stdout);
  assert.equal(summary.knowledge.inserted, 0);
  assert.equal(summary.conversations.turns, 2);
  const after = fs.statSync(dbPath);
  assert.equal(after.size, before.size);
  assert.equal(after.mtimeMs, before.mtimeMs);

  const check = new DatabaseSync(dbPath, { readOnly: true });
  t.after(() => check.close());
  const names = check.prepare("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'turn'").all().map((index) => index.name);
  assert.equal(names.includes("turn_hash_unique"), true, "dry run migrated the store");
  assert.equal(names.includes("turn_hash_active"), false);
  assert.equal(check.prepare("SELECT COUNT(*) AS n FROM turn").get().n, 0);
});
