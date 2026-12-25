import fs from "node:fs";
import path from "node:path";
import { splitTurn } from "./chunks.mjs";
import { MIN_CHARS } from "./chunks.mjs";
import {
  chunksPending,
  getMeta,
  insertChunks,
  markTurnSkipped,
  maxReferencedRows,
  pendingChunkIds,
  setMeta,
  stats,
  turnsWithoutChunks,
  updateChunkVectorsNoTx,
  writeEmbedMetaNoTx,
} from "./store.mjs";

// Chunking and embedding run on the derivative side: they can be interrupted at
// any point and resumed, because both steps are keyed to rows that are still
// marked as missing a chunk or still pending a vector.

const BYTES_PER_FLOAT = 4;

/** Rows currently in the flat vector file (0 when it does not exist yet). */
function vectorRows(vecPath, dim) {
  const rowBytes = dim * BYTES_PER_FLOAT;
  let size = 0;
  try {
    size = fs.statSync(vecPath).size;
  } catch (err) {
    if (err.code !== "ENOENT") throw err;
  }
  if (size % rowBytes !== 0) throw new Error("vector file is not aligned to " + rowBytes + " bytes: " + vecPath + " (" + size + " B)");
  return size / rowBytes;
}

/**
 * Reconcile the flat vector file with the rows the DB references.
 *
 * File row order is the source of vec_index, so the two must agree:
 * - tail rows above max(vec_index) + 1 are orphans from an interrupted append:
 *   they are unreachable, so truncating them is safe and keeps the next append
 *   from reusing their offsets by accident;
 * - a file shorter than max(vec_index) + 1 means live chunk rows point past EOF
 *   and scoring would read zeros/garbage: fail loudly instead of guessing;
 * - meta.vec_count names the file length, so it is synced to the surviving rows.
 *
 * Returns {rows, referenced, truncated}.
 */
export function reconcileVectors(store, vecPath, dim) {
  fs.mkdirSync(path.dirname(vecPath), { recursive: true });
  // The truncation must not race an appender: it appends under BEGIN IMMEDIATE,
  // so taking the same lock here guarantees its just-appended (not yet committed)
  // row is either invisible to us or already referenced by a committed chunk row
  // -- never an "orphan" we delete out from under it.
  store.exec("BEGIN IMMEDIATE");
  try {
    const referenced = maxReferencedRows(store);
    let rows = vectorRows(vecPath, dim);
    let truncated = false;
    if (rows > referenced) {
      fs.truncateSync(vecPath, referenced * dim * BYTES_PER_FLOAT);
      rows = referenced;
      truncated = true;
    } else if (rows < referenced) {
      throw new Error("vector file has " + rows + " rows but chunk rows reference " + referenced + ": " + vecPath);
    }
    if (String(getMeta(store, "vec_count") ?? "") !== String(rows)) setMeta(store, "vec_count", String(rows));
    store.exec("COMMIT");
    return { rows, referenced, truncated };
  } catch (err) {
    try {
      store.exec("ROLLBACK");
    } catch {
      // the transaction may already be gone; keep the original error
    }
    throw err;
  }
}

/** Chunk every active turn that has no chunks yet. */
export async function chunkPendingTurns({ store, tokenizer, window = 256, stride = 224, minChars = MIN_CHARS, limit = 2000 }) {
  let total = 0;
  for (;;) {
    const turns = turnsWithoutChunks(store, limit);
    if (turns.length === 0) break;
    for (const t of turns) {
      const parts = await splitTurn(t.text, tokenizer, { window, stride, minChars });
      if (parts.length === 0) {
        markTurnSkipped(store, t.id);
        continue;
      }
      insertChunks(store, t.id, parts);
      total += parts.length;
    }
    if (turns.length < limit) break;
  }
  return total;
}

/**
 * Embed pending chunks in batches and append their vectors to the flat file.
 *
 * Embedding is slow, so it runs without the SQLite write lock. The lock is taken
 * only for the append plus the chunk-row update, and inside it the pending set is
 * re-read: if another process (second dsh profile, index_bulk) indexed part of the
 * batch in the meantime, those vectors are dropped instead of appended twice.
 * `vec_count` is written in the same transaction as the rows it names, so a crash
 * can only leave orphan tail rows, which reconcileVectors truncates next run.
 */
export async function embedPendingChunks({ store, embedder, vecPath, embedVer, dim, batchSize = 32, limit = Number.POSITIVE_INFINITY, onProgress }) {
  fs.mkdirSync(path.dirname(vecPath), { recursive: true });
  reconcileVectors(store, vecPath, dim);
  let done = 0;
  let vecCount = vectorRows(vecPath, dim);
  const started = performance.now();
  while (done < limit) {
    const pending = chunksPending(store, Math.min(batchSize, limit - done));
    if (pending.length === 0) break;
    const res = await embedder.embed(pending.map((c) => c.text));
    if (!Array.isArray(res) || res.length !== pending.length) throw new Error("embedder returned " + (res?.length ?? "no") + " vectors for " + pending.length + " chunks");
    for (const r of res) {
      // Exact width: a model whose output is wider than the index dim must fail
      // instead of being silently truncated to the old width.
      if (!r || !r.vec || r.vec.length !== dim) throw new Error("embedder returned a vector of width " + (r?.vec?.length ?? "none") + ", expected dim=" + dim);
    }
    const wanted = new Map(pending.map((c, i) => [Number(c.id), res[i]]));

    let appended = 0;
    store.exec("BEGIN IMMEDIATE");
    try {
      // Re-read the file under the write lock: another process may have appended
      // rows while we were embedding.
      vecCount = vectorRows(vecPath, dim);
      const stillPending = pendingChunkIds(store, [...wanted.keys()]);
      const entries = [];
      const vectors = [];
      for (const [id, r] of wanted) {
        if (!stillPending.has(id)) continue;
        entries.push({ id, vec_index: vecCount + vectors.length });
        vectors.push(r.vec);
      }
      if (entries.length > 0) {
        const buf = Buffer.alloc(entries.length * dim * BYTES_PER_FLOAT);
        for (let i = 0; i < vectors.length; i++) {
          new Float32Array(buf.buffer, buf.byteOffset + i * dim * BYTES_PER_FLOAT, dim).set(vectors[i].subarray(0, dim));
        }
        fs.appendFileSync(vecPath, buf);
        vecCount += entries.length;
        updateChunkVectorsNoTx(store, entries);
        writeEmbedMetaNoTx(store, embedVer, vecCount, dim);
      }
      appended = entries.length;
      store.exec("COMMIT");
    } catch (err) {
      try {
        store.exec("ROLLBACK");
      } catch {
        // the transaction may already be gone; keep the original error
      }
      throw err;
    }
    done += appended;
    if (onProgress && appended > 0) onProgress({ done, vecCount, stats: stats(store), elapsedMs: performance.now() - started });
  }
  return { done, vecCount };
}
