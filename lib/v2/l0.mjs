// L0 retrieval: the existing append-only turn/chunk/vector index, unchanged.
// v2 only consumes it; capture and indexing stay identical to the legacy path.
import path from "node:path";
import { Embedder, Reranker, SharedTokenizer, memSnapshot } from "../engine.mjs";
import { chunkPendingTurns, embedPendingChunks } from "../indexer.mjs";
import { assemble, filterAvoidedTexts, isLowInformationTurn, isPromptEcho, rankTurns } from "../retrieval.mjs";
import { getMeta, loadIndex, loadVectors, maxVecIndex, turnMetaByIds } from "../store.mjs";

export function createL0({ db, cfg, logger = null, warnOnce = () => {} }) {
  const tokenizer = new SharedTokenizer(path.join(cfg.embedDir, "tokenizer.json"));
  let embedder = null;
  let embedderLoading = null;
  let reranker = null;
  let rerankerLoading = null;
  let warmup = null;
  let index = null;
  let indexing = false;
  let indexerRun = null;
  let closed = false;
  const vecPathOf = (ver) => path.join(cfg.storageDir, "vectors-" + ver + ".f32");

  async function ensureEmbedder() {
    if (closed) throw new Error("memory L0 is closed");
    if (embedder) return embedder;
    if (!embedderLoading) {
      embedderLoading = (async () => {
        const instance = new Embedder({ modelDir: cfg.embedDir, pooling: "mean", maxTokens: 256, batchSize: 8, threads: cfg.threads, tokenizer });
        await instance.load();
        embedder = instance;
        logger?.info?.("memory: embedder ready " + JSON.stringify({ timings: instance.timings, mem: memSnapshot() }));
        return instance;
      })();
      embedderLoading.catch(() => {}).finally(() => { embedderLoading = null; });
    }
    return embedderLoading;
  }

  async function ensureReranker() {
    if (closed) throw new Error("memory L0 is closed");
    if (reranker) return reranker;
    if (!rerankerLoading) {
      rerankerLoading = (async () => {
        const instance = new Reranker({
          modelDir: cfg.rerankDir,
          maxTokens: 256,
          queryMaxTokens: cfg.rerankQueryMaxTokens,
          batchSize: 16,
          threads: cfg.threads,
          tokenizer,
          cpuMemArena: cfg.cpuMemArena,
        });
        await instance.load();
        reranker = instance;
        logger?.info?.("memory: reranker ready " + JSON.stringify({ timings: instance.timings, mem: memSnapshot() }));
        return instance;
      })();
      rerankerLoading.catch(() => {}).finally(() => { rerankerLoading = null; });
    }
    return rerankerLoading;
  }

  async function ensureIndex() {
    const emb = await ensureEmbedder();
    const ver = path.basename(emb.dir);
    const generation = getMeta(db, "index_gen") ?? "0";
    if (index && index.ver === ver && index.generation === generation) return index;
    const metaVer = getMeta(db, "embed_ver");
    if (metaVer && metaVer !== ver) {
      warnOnce("embed-ver", "memory: embed_ver " + metaVer + " does not match " + ver + "; run scripts/index_bulk.mjs after switching models");
      return null;
    }
    const rows = loadIndex(db);
    if (rows.length === 0) return null;
    const dim = Number(db.prepare("SELECT v FROM meta WHERE k = 'vec_dim'").get()?.v ?? 384);
    const vecs = loadVectors(vecPathOf(ver), dim);
    const referenced = maxVecIndex(db) + 1;
    const rowsInFile = vecs.length / dim;
    if (rowsInFile < referenced) {
      warnOnce("vec-short", "memory: vector file has " + rowsInFile + " rows but chunks reference " + referenced + "; rebuild the index");
      return null;
    }
    index = { ver, generation, dim, rows, vecs };
    logger?.info?.("memory: index loaded " + JSON.stringify({ rows: rows.length, dim, mem: memSnapshot() }));
    return index;
  }

  function aggregateScores(idx, queryVec) {
    const { rows, vecs, dim } = idx;
    const best = new Map();
    for (let i = 0; i < rows.length; i += 1) {
      const row = rows[i];
      const base = row.vec_index * dim;
      let score = 0;
      for (let d = 0; d < dim; d += 1) score += queryVec[d] * vecs[base + d];
      const current = best.get(row.turn_id);
      if (current === undefined || score > current.score) best.set(row.turn_id, { score, chunk_id: row.chunk_id, char_start: row.char_start, char_end: row.char_end });
    }
    return best;
  }

  function runIndexer(chunkBudget = 2000, embedBudget = 64) {
    if (closed) return Promise.resolve();
    if (indexing) return indexerRun;
    indexing = true;
    indexerRun = (async () => {
      try {
        const emb = await ensureEmbedder();
        const ver = path.basename(emb.dir);
        await chunkPendingTurns({ store: db, tokenizer: tokenizer.get(), minChars: cfg.minChunkChars, limit: chunkBudget });
        const dim = Number(getMeta(db, "vec_dim") ?? 384);
        const res = await embedPendingChunks({ store: db, embedder: emb, vecPath: vecPathOf(ver), embedVer: ver, dim, batchSize: 16, limit: embedBudget });
        if (res.done > 0) index = null;
      } catch (err) {
        warnOnce("indexer", "memory indexer failed: " + err.message);
      } finally {
        indexing = false;
        indexerRun = null;
      }
    })();
    return indexerRun;
  }

  function warm() {
    if (closed) return Promise.resolve();
    if (!warmup) {
      warmup = (async () => {
        await ensureEmbedder();
        await ensureReranker();
        await runIndexer(2000, 64);
      })();
      warmup.catch(() => { warmup = null; });
    }
    return warmup;
  }

  async function search(query, k, withRerank = true, options = {}) {
    const {
      excludeSessionId = null,
      skipTurnIds = null,
      avoidTexts = [],
      echoQuery = query,
      similarity = 0.9,
      queryVec = null,
      pool = cfg.pool,
    } = options;
    const candidatePool = Math.max(1, Number(pool) || 1);
    await warm();
    const idx = await ensureIndex();
    if (!idx) return [];
    const emb = await ensureEmbedder();
    let vector = queryVec;
    if (!vector) {
      const [embedded] = await emb.embed([query]);
      vector = embedded.vec;
    }
    if (vector.length !== idx.dim) throw new Error("embedding dimension " + vector.length + " does not match index dim " + idx.dim + "; rebuild the index");
    const byTurn = aggregateScores(idx, vector);
    const ordered = [...byTurn.entries()].sort((a, b) => b[1].score - a[1].score);
    if (ordered.length === 0) return [];
    const windowSize = 200;
    const candidates = [];
    const poolMeta = new Map();
    for (let start = 0; start < ordered.length && candidates.length < candidatePool; start += windowSize) {
      const batch = ordered.slice(start, start + windowSize);
      const turnMeta = turnMetaByIds(db, batch.map(([turnId]) => turnId));
      for (const [turnId, hit] of batch) {
        const meta = turnMeta.get(turnId);
        if (!meta) continue;
        if (excludeSessionId && meta.session_id === excludeSessionId) continue;
        if (skipTurnIds && skipTurnIds.has(turnId)) continue;
        if (isLowInformationTurn({ userChars: meta.user_chars, asstChars: meta.asst_chars })) continue;
        candidates.push([turnId, hit]);
        poolMeta.set(turnId, meta);
        if (candidates.length >= candidatePool) break;
      }
    }
    if (candidates.length === 0) return [];
    const poolChunks = candidates.map(([turnId, hit]) => ({ chunk_id: hit.chunk_id, turn_id: turnId, score: hit.score, char_start: hit.char_start, char_end: hit.char_end }));
    const rerank = withRerank ? async (pairs) => (await ensureReranker()).score(pairs) : async (pairs) => pairs.map(() => 0);
    const ranked = await rankTurns({ chunks: poolChunks, turnMeta: poolMeta, pool: candidatePool, rerank, query, rerankMaxChars: cfg.rerankMaxChars });
    const assembled = assemble({ ranked, turnMeta: poolMeta, chunks: poolChunks, k: ranked.length, maxCharsPerItem: Number(cfg.injectL0MaxCharsPerItem ?? cfg.maxCharsPerItem) });
    const fresh = assembled.filter((item) => !isPromptEcho(item.text, echoQuery));
    // Keep anti-repeat here; exact/near display dedupe happens once in
    // injection.mjs after every layer has passed admission and quota.
    return filterAvoidedTexts(fresh, { similarity, avoidTexts });
  }

  async function close() {
    closed = true;
    await Promise.allSettled([warmup, indexerRun, embedderLoading, rerankerLoading].filter(Boolean));
    embedder?.release();
    reranker?.release();
    embedder = null;
    reranker = null;
  }

  return { ensureEmbedder, ensureReranker, ensureIndex, runIndexer, warm, search, close };
}
