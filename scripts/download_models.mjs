#!/usr/bin/env node
// Download the pinned ONNX checkpoints declared in models.lock.json.
//
//   node scripts/download_models.mjs [--models-dir DIR] [--only embed|rerank]
//                                    [--check] [--force]
//
// Files are verified by size and SHA-256 before being moved into place, so a
// partial or corrupted download is never used by the plugin. Re-running is
// cheap when the cache is already complete.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import crypto from "node:crypto";
import { once } from "node:events";

const REPO = path.resolve(new URL("..", import.meta.url).pathname);
const LOCK = path.join(REPO, "models.lock.json");

function usage() {
  console.log("usage: node scripts/download_models.mjs [--models-dir DIR] [--only embed|rerank] [--check] [--force]");
}

const args = process.argv.slice(2);
let modelsDir = process.env.RAG_MEM_MODELS_DIR || process.env.DSH_MEMORY_MODELS_DIR || path.join(os.homedir(), ".cache/rag-mem/models");
let only = null;
let checkOnly = false;
let force = false;
for (let i = 0; i < args.length; i++) {
  const arg = args[i];
  if (arg === "--models-dir") modelsDir = args[++i];
  else if (arg === "--only") only = args[++i];
  else if (arg === "--check") checkOnly = true;
  else if (arg === "--force") force = true;
  else if (arg === "-h" || arg === "--help") { usage(); process.exit(0); }
  else { console.error("unknown argument: " + arg); usage(); process.exit(2); }
}
if (!modelsDir) { console.error("empty --models-dir"); process.exit(2); }
if (only && !["embed", "rerank"].includes(only)) { console.error("--only must be embed or rerank"); process.exit(2); }

const lock = JSON.parse(fs.readFileSync(LOCK, "utf8"));
const wanted = only === "embed" ? "embedding" : only === "rerank" ? "reranker" : null;
const entries = Object.entries(lock.models).filter(([kind]) => wanted === null || kind === wanted);
if (entries.length === 0) { console.error("no matching models in " + LOCK); process.exit(2); }

function sha256File(file) {
  const hash = crypto.createHash("sha256");
  return new Promise((resolve, reject) => {
    const stream = fs.createReadStream(file);
    stream.on("data", (chunk) => hash.update(chunk));
    stream.on("error", reject);
    stream.on("end", () => resolve(hash.digest("hex")));
  });
}

async function verify(file, record) {
  let stat;
  try { stat = fs.statSync(file); } catch { return false; }
  if (!stat.isFile() || stat.size !== record.size) return false;
  return (await sha256File(file)) === record.sha256;
}

async function download(file, record) {
  const tmp = file + ".part";
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.rmSync(tmp, { force: true });
  const res = await fetch(record.url, { redirect: "follow" });
  if (!res.ok) throw new Error("HTTP " + res.status + " for " + record.url);
  const hash = crypto.createHash("sha256");
  let bytes = 0;
  const out = fs.createWriteStream(tmp);
  try {
    for await (const chunk of res.body) {
      hash.update(chunk);
      bytes += chunk.length;
      if (!out.write(chunk)) await once(out, "drain");
    }
    out.end();
    await once(out, "finish");
  } catch (err) {
    out.destroy();
    fs.rmSync(tmp, { force: true });
    throw err;
  }
  if (bytes !== record.size) {
    fs.rmSync(tmp, { force: true });
    throw new Error("size mismatch for " + record.url + ": got " + bytes + ", expected " + record.size);
  }
  const digest = hash.digest("hex");
  if (digest !== record.sha256) {
    fs.rmSync(tmp, { force: true });
    throw new Error("sha256 mismatch for " + record.url + ": got " + digest + ", expected " + record.sha256);
  }
  fs.renameSync(tmp, file);
}

let failed = 0;
for (const [kind, model] of entries) {
  const dir = path.join(modelsDir, model.dir);
  console.log(kind + ": " + model.id + "@" + model.revision.slice(0, 12) + " -> " + dir);
  for (const record of model.files) {
    const file = path.join(dir, record.path);
    const ok = await verify(file, record);
    if (ok) {
      console.log("  ok   " + record.path + " (" + record.size + " bytes)");
      continue;
    }
    if (checkOnly) {
      failed++;
      console.log("  MISS " + record.path);
      continue;
    }
    console.log("  get  " + record.path + " (" + record.size + " bytes)");
    try {
      await download(file, record);
      console.log("  done " + record.path);
    } catch (err) {
      failed++;
      console.error("  FAIL " + record.path + ": " + err.message);
    }
  }
}
if (failed) {
  console.error(failed + " model file(s) missing or invalid; install aborted");
  process.exit(1);
}
console.log("model cache ready: " + modelsDir);
