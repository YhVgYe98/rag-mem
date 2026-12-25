#!/usr/bin/env node
// Cold start: copy Hindsight's two memory layers into rag-mem.
//
//   knowledge: the bank's mental-model pages (long markdown) are split into
//              <=maxChars atoms and stored in the plugin's knowledge table with
//              scope "global" (visible from every workspace), embedded with the
//              plugin's hs-embed-1 checkpoint;
//   raw:       Hindsight conversation documents (dsh JSONL transcripts and
//              Hermes platform transcripts) become turn rows; run
//              scripts/index_bulk.mjs afterwards to chunk + embed them.
//
// Re-running is safe: atoms dedupe on (scope, normalized text) and turns dedupe
// on the text SHA-1, the same rules the live plugin uses.
//
//   node scripts/import_hindsight.mjs [--api-url http://127.0.0.1:9177]
//     [--bank dsh] [--storage ~/.dsh/storages/memory]
//     [--models-dir ~/.cache/rag-mem/models]
//     [--only all|knowledge|conversations] [--knowledge-scope global]
//     [--max-chars 100] [--threads 3] [--batch 16] [--dry-run]
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { DatabaseSync } from "node:sqlite";
import { Embedder, SharedTokenizer } from "../lib/engine.mjs";
import { pageType, parseConversationDocument, splitKnowledgeContent } from "../lib/hindsight-import.mjs";
import { insertKnowledge, knowledgeEmbeddingText } from "../lib/knowledge.mjs";
import { openStore, putTurn, sha1 } from "../lib/store.mjs";

const SCRIPT = fileURLToPath(import.meta.url);

function usage() {
  console.log([
    "usage: node scripts/import_hindsight.mjs [options]",
    "  --api-url URL        Hindsight base URL (default http://127.0.0.1:9177)",
    "  --bank ID            Hindsight bank id (default dsh)",
    "  --storage DIR        rag-mem storage dir (default ~/.dsh/storages/memory)",
    "  --models-dir DIR     model cache (default ~/.cache/rag-mem/models)",
    "  --only MODE          all | knowledge | conversations (default all)",
    "  --knowledge-scope S  scope for imported atoms (default global)",
    "  --max-chars N        atom character cap (default 100)",
    "  --threads N          ONNX intra-op threads (default 3)",
    "  --batch N            embedding batch size (default 16)",
    "  --dry-run            fetch/parse and report counts only; write nothing",
  ].join("\n"));
}

function parseArgs(argv) {
  const options = {
    apiUrl: "http://127.0.0.1:9177",
    bank: "dsh",
    storage: process.env.MEMORY_DIR || path.join(os.homedir(), ".dsh/storages/memory"),
    modelsDir: process.env.RAG_MEM_MODELS_DIR || process.env.DSH_MEMORY_MODELS_DIR || path.join(os.homedir(), ".cache/rag-mem/models"),
    only: "all",
    knowledgeScope: "global",
    maxChars: 100,
    threads: 3,
    batch: 16,
    dryRun: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--api-url") options.apiUrl = argv[++i];
    else if (arg === "--bank") options.bank = argv[++i];
    else if (arg === "--storage") options.storage = argv[++i];
    else if (arg === "--models-dir") options.modelsDir = argv[++i];
    else if (arg === "--only") options.only = argv[++i];
    else if (arg === "--knowledge-scope") options.knowledgeScope = argv[++i];
    else if (arg === "--max-chars") options.maxChars = Number(argv[++i]);
    else if (arg === "--threads") options.threads = Number(argv[++i]);
    else if (arg === "--batch") options.batch = Number(argv[++i]);
    else if (arg === "--dry-run") options.dryRun = true;
    else if (arg === "-h" || arg === "--help") { usage(); process.exit(0); }
    else { console.error("unknown argument: " + arg); usage(); process.exit(2); }
  }
  if (!["all", "knowledge", "conversations"].includes(options.only)) { console.error("--only must be all, knowledge or conversations"); process.exit(2); }
  if (!Number.isInteger(options.maxChars) || options.maxChars < 20) { console.error("--max-chars must be an integer >= 20"); process.exit(2); }
  return options;
}

async function getJson(url) {
  const response = await fetch(url, { signal: AbortSignal.timeout(120000) });
  if (!response.ok) throw new Error("HTTP " + response.status + " for " + url);
  return response.json();
}

function bankUrl(options, suffix) {
  return String(options.apiUrl).replace(/\/+$/, "") + "/v1/default/banks/" + encodeURIComponent(options.bank) + suffix;
}

async function fetchPages(options) {
  const list = await getJson(bankUrl(options, "/mental-models?limit=100"));
  const pages = [];
  for (const item of list.items ?? []) {
    const detail = await getJson(bankUrl(options, "/mental-models/" + encodeURIComponent(item.id)));
    pages.push({ id: item.id, name: detail.name ?? item.name ?? "knowledge", content: String(detail.content ?? "") });
  }
  return pages;
}

export function collectKnowledgeAtoms(pages, maxChars) {
  const atoms = [];
  const seen = new Set();
  for (const page of pages) {
    const type = pageType(page.name);
    for (const text of splitKnowledgeContent(page.content, { maxChars })) {
      const key = text.toLowerCase().replace(/\s+/g, " ");
      if (seen.has(key)) continue;
      seen.add(key);
      atoms.push({ text, type, page: page.name });
    }
  }
  return atoms;
}

async function fetchDocumentSummaries(options) {
  const docs = [];
  let offset = 0;
  for (;;) {
    const page = await getJson(bankUrl(options, "/documents?limit=200&offset=" + offset));
    const items = page.items ?? [];
    docs.push(...items);
    offset += items.length;
    if (items.length === 0 || offset >= Number(page.total ?? docs.length)) break;
  }
  return docs;
}

function looksConversational(meta) {
  if (!meta || typeof meta !== "object") return false;
  if (meta.source === "chat") return true;
  return typeof meta.platform === "string" && meta.platform.length > 0;
}

async function loadEmbedder(options) {
  const embedDir = path.join(options.modelsDir, "hs-embed-1-onnx");
  const tokenizerPath = path.join(embedDir, "tokenizer.json");
  if (!fs.existsSync(tokenizerPath)) {
    throw new Error("embedding model missing at " + embedDir + "; run scripts/download_models.mjs first");
  }
  const tokenizer = new SharedTokenizer(tokenizerPath);
  const embedder = new Embedder({ modelDir: embedDir, pooling: "mean", maxTokens: 256, batchSize: options.batch, threads: options.threads, tokenizer });
  await embedder.load();
  return { embedder, embedVer: path.basename(embedDir) };
}

async function importKnowledge(db, options) {
  const pages = await fetchPages(options);
  const atoms = collectKnowledgeAtoms(pages, options.maxChars);
  const result = { pages: pages.length, atoms: atoms.length, inserted: 0, duplicates: 0, embedVer: null, sample: atoms.slice(0, 5) };
  console.log("knowledge pages:", pages.length, "atoms:", atoms.length);
  if (options.dryRun) return result;
  const { embedder, embedVer } = await loadEmbedder(options);
  result.embedVer = embedVer;
  for (let start = 0; start < atoms.length; start += options.batch) {
    const batch = atoms.slice(start, start + options.batch);
    const vectors = await embedder.embed(batch.map((atom) => knowledgeEmbeddingText(atom)));
    db.exec("BEGIN IMMEDIATE");
    try {
      for (let index = 0; index < batch.length; index += 1) {
        const inserted = insertKnowledge(db, {
          scope: options.knowledgeScope,
          text: batch[index].text,
          type: batch[index].type,
          importance: 2,
          sourceTurns: [],
          embedding: vectors[index].vec,
          embedVer,
        });
        if (inserted.inserted) result.inserted += 1;
        else result.duplicates += 1;
      }
      db.exec("COMMIT");
    } catch (err) {
      db.exec("ROLLBACK");
      throw err;
    }
    if (start % (options.batch * 20) === 0) {
      console.log("  embedded", Math.min(start + batch.length, atoms.length), "/", atoms.length);
    }
  }
  return result;
}

async function importConversations(db, options) {
  const summaries = await fetchDocumentSummaries(options);
  const conversational = summaries.filter((summary) => looksConversational((summary.document_metadata || {})));
  const result = { documents: summaries.length, candidates: conversational.length, sessions: 0, turns: 0, duplicates: 0, skipped: 0 };
  console.log("documents:", summaries.length, "conversational candidates:", conversational.length);
  for (const summary of conversational) {
    const detail = await getJson(bankUrl(options, "/documents/" + encodeURIComponent(summary.id)));
    const meta = detail.document_metadata || summary.document_metadata || {};
    const parsed = parseConversationDocument(String(detail.original_text ?? ""));
    if (!parsed) { result.skipped += 1; continue; }
    const harness = parsed.kind;
    const sessionId = String(meta.session_id || meta.chat_id || detail.id);
    const project = meta.chat_name ? String(meta.chat_name) : null;
    let seq = 0;
    if (!options.dryRun) db.exec("BEGIN IMMEDIATE");
    try {
      for (const turn of parsed.turns) {
        seq += 1;
        const text = [turn.user, turn.asst].filter(Boolean).join("\n\n");
        if (!text) continue;
        if (options.dryRun) { result.turns += 1; continue; }
        const inserted = putTurn(db, {
          harness,
          session_id: sessionId,
          turn_key: detail.id + ":" + seq,
          seq,
          project,
          cwd: null,
          ts: turn.ts,
          user_text: turn.user,
          asst_text: turn.asst,
          text,
          chars: Array.from(text).length,
          hash: sha1(text),
        });
        if (inserted) result.turns += 1;
        else result.duplicates += 1;
      }
      if (!options.dryRun) db.exec("COMMIT");
      result.sessions += 1;
    } catch (err) {
      if (!options.dryRun) db.exec("ROLLBACK");
      throw err;
    }
    if (result.sessions % 20 === 0) console.log("  imported", result.sessions, "documents");
  }
  return result;
}

// A dry run must not create or migrate the target store. An existing database is
// opened read-only; a missing one is replaced by an in-memory schema so the
// import helpers can still run their queries without writing anything to disk.
function openDryRunStore(dbPath) {
  if (fs.existsSync(dbPath)) return new DatabaseSync(dbPath, { readOnly: true });
  const db = new DatabaseSync(":memory:");
  db.exec(fs.readFileSync(new URL("../docs/schema.sql", import.meta.url), "utf8"));
  return db;
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  console.log(JSON.stringify({ apiUrl: options.apiUrl, bank: options.bank, storage: options.storage, only: options.only, dryRun: options.dryRun }));
  const dbPath = path.join(options.storage, "memory.db");
  const db = options.dryRun ? openDryRunStore(dbPath) : openStore(dbPath);
  const started = Date.now();
  try {
    const summary = {};
    if (options.only === "all" || options.only === "knowledge") {
      summary.knowledge = await importKnowledge(db, options);
    }
    if (options.only === "all" || options.only === "conversations") {
      summary.conversations = await importConversations(db, options);
    }
    console.log("done in", ((Date.now() - started) / 1000).toFixed(1) + "s");
    console.log(JSON.stringify(summary, (key, value) => key === "sample" ? value.map((atom) => atom.text.slice(0, 60)) : value, 2));
    if (!options.dryRun && summary.conversations && summary.conversations.turns > 0) {
      console.log("\nnext: node scripts/index_bulk.mjs    # chunk + embed the imported turns");
    }
  } finally {
    db.close();
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === SCRIPT) {
  main().catch((err) => {
    console.error("import failed:", err.message);
    process.exit(1);
  });
}
