import fs from "node:fs";
import path from "node:path";
import * as ort from "onnxruntime-node";
import { Tokenizer } from "tokenizers";

// in-process CPU inference for the two small HuggingFace models this plugin
// uses. Nothing here knows about turns, chunks or the database: the layer above
// passes text in and gets vectors or scores out.
const ORT_OPTS = { interOpNumThreads: 1, graphOptimizationLevel: "all" };

/** Read RSS/high-water from /proc so the plugin can log its real footprint. */
export function memSnapshot() {
  try {
    const lines = fs.readFileSync("/proc/self/status", "utf8").split("\n");
    const field = (k) => {
      const hit = lines.find((l) => l.startsWith(k + ":"));
      return hit ? Number(hit.split(/\s+/)[1]) / 1024 : 0;
    };
    return { rssMB: +field("VmRSS").toFixed(1), hwmMB: +field("VmHWM").toFixed(1) };
  } catch {
    // /proc is Linux-only; a missing snapshot must never fail a model load.
    return {};
  }
}

// The two models ship the same BPE vocabulary (580k merges ~ 315MB of RSS), so
// one tokenizer instance serves both; loading it twice wastes memory for nothing.
export class SharedTokenizer {
  constructor(file) {
    this.file = file;
    this.tok = null;
  }
  get() {
    if (!this.tok) this.tok = Tokenizer.fromFile(this.file);
    return this.tok;
  }
}

function padBatch(encodings) {
  const B = encodings.length;
  const maxLen = Math.max(...encodings.map((e) => e.length));
  const ids = new BigInt64Array(B * maxLen);
  const mask = new BigInt64Array(B * maxLen);
  encodings.forEach((idsArr, i) => {
    for (let j = 0; j < idsArr.length; j++) {
      ids[i * maxLen + j] = BigInt(idsArr[j]);
      mask[i * maxLen + j] = 1n;
    }
  });
  return { ids, mask, dims: [B, maxLen] };
}

// Longest-first batching keeps padding waste down. Batches carry the original
// indices because every caller needs results in input order.
function makeBatches(n, batchSize, lenOf) {
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => lenOf(a) - lenOf(b));
  const batches = [];
  for (let s = 0; s < order.length; s += batchSize) batches.push(order.slice(s, s + batchSize));
  return batches;
}

async function encodeAll(tokenizer, texts, maxTokens, addSpecialTokens) {
  const encs = await Promise.all(texts.map((t) => tokenizer.encode(t, null, { addSpecialTokens })));
  return encs.map((e) => {
    const ids = e.getIds();
    return ids.length > maxTokens ? ids.slice(0, maxTokens) : ids;
  });
}

export class Embedder {
  // pooling: "mean" for ModernBERT checkpoints, "cls" for xlm-roberta style ones.
  constructor({ modelDir, modelFile = "model.onnx", pooling = "mean", maxTokens = 256, batchSize = 8, threads = 4, tokenizer }) {
    this.dir = modelDir;
    this.modelFile = modelFile;
    this.pooling = pooling;
    this.maxTokens = maxTokens;
    this.batchSize = batchSize;
    this.threads = threads;
    this.tokenizer = tokenizer;
    this.timings = { tokenizerMs: 0, sessionMs: 0 };
  }

  async load() {
    let t = performance.now();
    this.tok = this.tokenizer ? this.tokenizer.get() : Tokenizer.fromFile(path.join(this.dir, "tokenizer.json"));
    this.timings.tokenizerMs = +(performance.now() - t).toFixed(1);
    t = performance.now();
    this.sess = await ort.InferenceSession.create(path.join(this.dir, this.modelFile), { ...ORT_OPTS, intraOpNumThreads: this.threads });
    this.timings.sessionMs = +(performance.now() - t).toFixed(1);
    this.idsName = this.sess.inputNames.find((n) => /ids/i.test(n));
    this.maskName = this.sess.inputNames.find((n) => /mask/i.test(n));
    return this;
  }

  async embed(texts) {
    const out = new Array(texts.length);
    for (const batch of makeBatches(texts.length, this.batchSize, (i) => texts[i].length)) {
      const padded = await encodeAll(this.tok, batch.map((i) => texts[i]), this.maxTokens, true);
      const { ids, mask, dims } = padBatch(padded);
      const feeds = { [this.idsName]: new ort.Tensor("int64", ids, dims) };
      if (this.maskName) feeds[this.maskName] = new ort.Tensor("int64", mask, dims);
      const res = await this.sess.run(feeds);
      const hidden = res[this.sess.outputNames[0]];
      const [, seq, dim] = hidden.dims;
      const data = hidden.data;
      for (let b = 0; b < padded.length; b++) {
        const v = new Float32Array(dim);
        if (this.pooling === "cls") {
          const base = b * seq * dim;
          for (let d = 0; d < dim; d++) v[d] = data[base + d];
        } else {
          let cnt = 0;
          for (let j = 0; j < seq; j++) {
            if (mask[b * seq + j] === 0n) continue;
            cnt++;
            const off = (b * seq + j) * dim;
            for (let d = 0; d < dim; d++) v[d] += data[off + d];
          }
          for (let d = 0; d < dim; d++) v[d] /= cnt;
        }
        let norm = 0;
        for (let d = 0; d < dim; d++) norm += v[d] * v[d];
        norm = Math.sqrt(norm) || 1;
        for (let d = 0; d < dim; d++) v[d] /= norm;
        out[batch[b]] = { vec: v, nTok: padded[b].length };
      }
    }
    return out;
  }

  release() {
    this.sess?.release?.();
    this.sess = null;
  }
}

// The cross-encoder encodes [query, passage] as one pair, so a long query eats
// the passage budget: past ~250 query tokens the model never sees the passage
// and every candidate gets the same score. Both sides are capped before the pair
// is encoded so the passage always occupies the remaining window.
const DEFAULT_RERANK_QUERY_MAX_TOKENS = 96;
const PAIR_SPECIAL_TOKENS = 4;

async function sideIds(tokenizer, text) {
  const encoded = await tokenizer.encode(text, null, { addSpecialTokens: false });
  return encoded.getIds();
}

async function headTailText(tokenizer, ids, maxTokens) {
  const head = Math.ceil(maxTokens / 2);
  const tail = maxTokens - head;
  const parts = [];
  const first = await tokenizer.decode(ids.slice(0, head), true);
  if (first) parts.push(first);
  if (tail > 0) {
    const last = await tokenizer.decode(ids.slice(-tail), true);
    if (last) parts.push(last);
  }
  return parts.join("\n");
}

/**
 * Fit one [query, passage] pair into the reranker window: the query is capped at
 * queryMaxTokens (head and tail, so a pasted block keeps both its instruction and
 * its question) and the passage gets what is left.
 *
 * @param {{encode: Function, decode: Function}} tokenizer
 * @param {string} query
 * @param {string} passage
 * @param {{queryMaxTokens?: number, maxTokens?: number}} [options]
 * @returns {Promise<[string, string]>}
 */
export async function fitPairTexts(tokenizer, query, passage, options = {}) {
  const { queryMaxTokens = DEFAULT_RERANK_QUERY_MAX_TOKENS, maxTokens = 256 } = options;
  const qText = String(query ?? "");
  const pText = String(passage ?? "");
  const qIds = await sideIds(tokenizer, qText);
  let fittedQuery = qText;
  let queryTokens = qIds.length;
  if (queryTokens > queryMaxTokens) {
    fittedQuery = await headTailText(tokenizer, qIds, queryMaxTokens);
    queryTokens = queryMaxTokens;
  }
  const passageBudget = Math.max(32, maxTokens - queryTokens - PAIR_SPECIAL_TOKENS);
  const pIds = await sideIds(tokenizer, pText);
  const fittedPassage = pIds.length > passageBudget ? await tokenizer.decode(pIds.slice(0, passageBudget), true) : pText;
  return [fittedQuery, fittedPassage];
}

export class Reranker {
  constructor({ modelDir, modelFile = "onnx/model.onnx", maxTokens = 256, queryMaxTokens = DEFAULT_RERANK_QUERY_MAX_TOKENS, batchSize = 16, threads = 4, tokenizer, cpuMemArena = true }) {
    this.dir = modelDir;
    this.modelFile = modelFile;
    this.maxTokens = maxTokens;
    this.queryMaxTokens = queryMaxTokens;
    this.batchSize = batchSize;
    this.threads = threads;
    this.tokenizer = tokenizer;
    // A rerank batch allocates large scratch buffers; the arena keeps them and
    // grows RSS by ~250 MB. Disable it when the host is memory-bound.
    this.cpuMemArena = cpuMemArena;
    this.timings = { tokenizerMs: 0, sessionMs: 0 };
  }

  async load() {
    let t = performance.now();
    this.tok = this.tokenizer ? this.tokenizer.get() : Tokenizer.fromFile(path.join(this.dir, "tokenizer.json"));
    this.timings.tokenizerMs = +(performance.now() - t).toFixed(1);
    t = performance.now();
    this.sess = await ort.InferenceSession.create(path.join(this.dir, this.modelFile), {
      ...ORT_OPTS,
      intraOpNumThreads: this.threads,
      enableCpuMemArena: this.cpuMemArena,
      enableMemPattern: this.cpuMemArena,
    });
    this.timings.sessionMs = +(performance.now() - t).toFixed(1);
    this.idsName = this.sess.inputNames.find((n) => /ids/i.test(n));
    this.maskName = this.sess.inputNames.find((n) => /mask/i.test(n));
    this.typeName = this.sess.inputNames.find((n) => /type/i.test(n));
    return this;
  }

  async score(pairs) {
    const out = new Array(pairs.length);
    for (const batch of makeBatches(pairs.length, this.batchSize, (i) => pairs[i][0].length + pairs[i][1].length)) {
      const encs = await Promise.all(batch.map(async (i) => {
        const [query, passage] = await fitPairTexts(this.tok, pairs[i][0], pairs[i][1], {
          queryMaxTokens: this.queryMaxTokens,
          maxTokens: this.maxTokens,
        });
        return this.tok.encode(query, passage, { addSpecialTokens: true });
      }));
      const padded = encs.map((e) => {
        const ids = e.getIds();
        return ids.length > this.maxTokens ? ids.slice(0, this.maxTokens) : ids;
      });
      const { ids, mask, dims } = padBatch(padded);
      const feeds = { [this.idsName]: new ort.Tensor("int64", ids, dims) };
      if (this.maskName) feeds[this.maskName] = new ort.Tensor("int64", mask, dims);
      if (this.typeName) feeds[this.typeName] = new ort.Tensor("int64", new BigInt64Array(dims[0] * dims[1]), dims);
      const res = await this.sess.run(feeds);
      const logits = res[this.sess.outputNames[0]];
      const cols = logits.dims[logits.dims.length - 1];
      for (let b = 0; b < batch.length; b++) out[batch[b]] = logits.data[b * cols];
    }
    return out;
  }

  release() {
    this.sess?.release?.();
    this.sess = null;
  }
}
