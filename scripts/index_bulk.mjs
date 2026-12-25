import fs from "node:fs";
import path from "node:path";
import { Embedder, SharedTokenizer, memSnapshot } from "../lib/engine.mjs";
import { chunkPendingTurns, embedPendingChunks } from "../lib/indexer.mjs";
import { openStore, stats } from "../lib/store.mjs";
import { EMBED_DIR } from "./model-paths.mjs";

// Bulk backfill for the imported history: chunk every active turn, then embed
// the windows in batches until the queue drains. Resumable -- rerun it after an
// interruption and it continues from the pending rows.
const storageDir = process.env.MEMORY_DIR ?? path.join(process.env.HOME ?? "", ".dsh/storages/memory");
const embedDir = EMBED_DIR;
const threads = Number(process.env.THREADS ?? 3);
const batch = Number(process.env.BATCH ?? 16);
const dim = Number(process.env.DIM ?? 384);
const embedVer = process.env.EMBED_VER ?? path.basename(embedDir);

const db = openStore(path.join(storageDir, "memory.db"));
const tokenizer = new SharedTokenizer(path.join(embedDir, "tokenizer.json"));
console.log("start", JSON.stringify(stats(db)), JSON.stringify(memSnapshot()));

const minChars = Number(process.env.MIN_CHARS ?? 8);
const made = await chunkPendingTurns({ store: db, tokenizer: tokenizer.get(), minChars });
console.log("chunks", made, JSON.stringify(stats(db)));

const emb = new Embedder({ modelDir: embedDir, pooling: "mean", maxTokens: 256, batchSize: batch, threads, tokenizer });
await emb.load();
console.log("embedder ready", JSON.stringify(emb.timings));

const t0 = performance.now();
let lastLog = 0;
const res = await embedPendingChunks({
  store: db,
  embedder: emb,
  vecPath: path.join(storageDir, "vectors-" + embedVer + ".f32"),
  embedVer,
  dim,
  batchSize: batch,
  onProgress: ({ done, vecCount, elapsedMs }) => {
    if (performance.now() - lastLog < 20_000) return;
    lastLog = performance.now();
    console.log("embedded", done, "vecs", vecCount, (elapsedMs / 1000).toFixed(0) + "s", ((vecCount * 200) / (elapsedMs / 1000) | 0) + " ch/s", JSON.stringify(memSnapshot()));
  },
});
const dt = (performance.now() - t0) / 1000;
console.log("done", JSON.stringify(res), dt.toFixed(1) + "s", JSON.stringify(stats(db)), JSON.stringify(memSnapshot()));
console.log("vec bytes", fs.statSync(path.join(storageDir, "vectors-" + embedVer + ".f32")).size);
