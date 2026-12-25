#!/usr/bin/env node
// Manual recall against the on-disk index -- the same retrieval and filtering
// the plugin's memory_search tool runs (lib/index.js search()), without booting
// dsh. Useful for checking whether a query is answerable from history and for
// tuning pool/rerank knobs. This is a local diagnostic tool: like the raw store,
// its output is NOT redacted (the plugin redacts on the way into a prompt).
//
//   node scripts/query.mjs "how did we fix the zstd session parser"
//   node scripts/query.mjs "..." --k 3 --no-rerank
import path from "node:path";
import { Embedder, Reranker, SharedTokenizer } from "../lib/engine.mjs";
import { loadIndex, loadVectors, openStore, turnMetaByIds } from "../lib/store.mjs";
import { aggregateByTurn, assemble, dedupeItems, isLowInformationTurn, isPromptEcho, rankTurns } from "../lib/retrieval.mjs";
import { EMBED_DIR, RERANK_DIR } from "./model-paths.mjs";

const env = process.env;
const STORAGE = env.MEMORY_DIR ?? path.join(env.HOME ?? "", ".dsh/storages/memory");
// EMBED_DIR / RERANK_DIR come from model-paths.mjs, with EMBED_DIR/RERANK_DIR env overrides.
const THREADS = Number(env.THREADS ?? 3);

// Same knobs the memory_search tool runs with (defaults in lib/config.mjs):
// top pool turns by dense score are reranked, then up to k passages of at most
// 2000 chars are cut and deduped.
const DEFAULT_K = 5;
const DEFAULT_POOL = 20;
const DEFAULT_CHARS = 2000;
const RERANK_MAX_CHARS = 1000;
const SIMILARITY = 0.9;

const argv = process.argv.slice(2);
const positional = argv.filter((a) => !a.startsWith("--"));
const flag = (name) => argv.includes("--" + name);
const value = (name, fallback) => {
  const hit = argv.find((a) => a.startsWith("--" + name + "="));
  if (hit) return hit.slice(name.length + 3);
  const index = argv.indexOf("--" + name);
  return index >= 0 && argv[index + 1] !== undefined ? argv[index + 1] : fallback;
};

if (positional.length === 0) {
  console.error('usage: node scripts/query.mjs "query text" [--k 5] [--pool 20] [--chars 2000] [--no-rerank]');
  process.exit(2);
}
const query = positional.find((a) => !/^\d+$/.test(a));
const k = Math.max(0, Math.trunc(Number(value("k", DEFAULT_K))));
const pool = Math.max(1, Math.trunc(Number(value("pool", DEFAULT_POOL))));
const maxCharsPerItem = Math.max(1, Math.trunc(Number(value("chars", DEFAULT_CHARS))));

const db = openStore(path.join(STORAGE, "memory.db"));
const tokenizer = new SharedTokenizer(path.join(EMBED_DIR, "tokenizer.json"));
const embedder = new Embedder({ modelDir: EMBED_DIR, pooling: "mean", maxTokens: 256, batchSize: 8, threads: THREADS, tokenizer });
await embedder.load();
const dim = Number(db.prepare("SELECT v FROM meta WHERE k = 'vec_dim'").get()?.v ?? 384);
const rows = loadIndex(db);
if (rows.length === 0) {
  console.error("nothing is indexed in " + STORAGE + ": run scripts/index_bulk.mjs first");
  process.exit(1);
}
const vecs = loadVectors(path.join(STORAGE, "vectors-" + path.basename(embedder.dir) + ".f32"), dim);
const [q] = await embedder.embed([query]);

const started = process.hrtime.bigint();
// Flat scan over every indexed chunk, like the plugin: a chunk row reads the
// vector row its vec_index points at. The flat file keeps rows for rewound
// chunks, so indexes are not contiguous; scoreChunks' dense layout only holds
// when they are, which is why the dot product stays here.
const chunks = new Array(rows.length);
for (let i = 0; i < rows.length; i++) {
  const base = rows[i].vec_index * dim;
  let score = 0;
  for (let d = 0; d < dim; d++) score += q.vec[d] * vecs[base + d];
  chunks[i] = { chunk_id: rows[i].chunk_id, turn_id: rows[i].turn_id, score, char_start: rows[i].char_start, char_end: rows[i].char_end };
}
// Best chunk per turn. Turn text is what makes up the whole 24 M-char corpus, so
// it is fetched by id only for candidates that can still fill the pool, 200 at a
// time; filtering runs before the cut or a skipped hit would eat the k budget.
const ordered = [...aggregateByTurn(chunks).entries()].sort((a, b) => b[1].score - a[1].score);
const WINDOW = 200;
const poolChunks = [];
const poolMeta = new Map();
for (let start = 0; start < ordered.length && poolChunks.length < pool; start += WINDOW) {
  const batch = ordered.slice(start, start + WINDOW);
  const turnMeta = turnMetaByIds(db, batch.map(([turnId]) => turnId));
  for (const [turnId, hit] of batch) {
    const meta = turnMeta.get(turnId);
    // loadIndex already drops rewound turns; a turn that vanished between the
    // two reads has no metadata and cannot be ranked.
    if (!meta) continue;
    // "继续" with no reply is the prompt echoed back, not evidence.
    if (isLowInformationTurn({ userChars: meta.user_chars, asstChars: meta.asst_chars })) continue;
    poolChunks.push({ chunk_id: hit.chunk_id, turn_id: turnId, score: hit.score, char_start: hit.char_start, char_end: hit.char_end });
    poolMeta.set(turnId, meta);
    if (poolChunks.length >= pool) break;
  }
}

const reranker = new Reranker({ modelDir: RERANK_DIR, maxTokens: 256, batchSize: 16, threads: THREADS, tokenizer });
const rerank = flag("no-rerank")
  ? async (pairs) => pairs.map(() => 0)
  : async (pairs) => { await reranker.load(); return reranker.score(pairs); };
const ranked = await rankTurns({ chunks: poolChunks, turnMeta: poolMeta, pool, rerank, query, rerankMaxChars: RERANK_MAX_CHARS });
const assembled = assemble({ ranked, turnMeta: poolMeta, chunks: poolChunks, k: ranked.length, maxCharsPerItem });
// Drop passages that are just this prompt handed back, then collapse identical
// and near-identical ones; k is filled from the rest of the pool.
const items = dedupeItems(assembled.filter((item) => !isPromptEcho(item.text, query)), { k, similarity: SIMILARITY });
const ms = Number(process.hrtime.bigint() - started) / 1e6;

const turns = new Set(rows.map((r) => r.turn_id)).size;
console.error("indexed " + rows.length + " chunks / " + turns + " turns, query " + JSON.stringify(query) + " in " + ms.toFixed(0) + " ms" + (flag("no-rerank") ? " (dense only)" : ""));
if (items.length === 0) console.log("no matching history");
for (const [i, item] of items.entries()) {
  // Same local calendar as the injected provenance prefix; hard-coding a zone
  // would disagree with dayOf() whenever the host runs elsewhere.
  const when = item.ts ? new Date(item.ts).toLocaleDateString("sv-SE") : "unknown date";
  console.log("");
  console.log("[" + (i + 1) + "] " + item.score.toFixed(4) + "  " + when + "  " + [item.harness, item.project].filter(Boolean).join(" / ") + "  " + item.session_id + "  turn:" + item.turn_id + (item.truncated ? "  (truncated)" : ""));
  console.log(item.text.split("\n").slice(0, 12).join("\n"));
}
embedder.release();
reranker.release();
db.close();
