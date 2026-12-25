// Retrieval math and evidence assembly for the memory plugin.
//
// Everything here is pure: the embedder and the cross-encoder reranker are
// injected by the caller (lib/engine.mjs owns onnxruntime, lib/store.mjs owns
// sqlite), so this module stays testable without native dependencies.

import { snapToNatural } from "./snap.mjs";
import { jaccard, normalizeText, shingles } from "./shingle.mjs";

export { normalizeText };

const DEFAULT_POOL = 20;
const DEFAULT_RERANK_MAX_CHARS = 1000;
const DEFAULT_MAX_CHARS_PER_ITEM = 2000;

/**
 * Dot-product scores between one query vector and `n` stored vectors.
 * Vectors are assumed to be L2-normalized (the store writes them that way), so
 * the dot product is the cosine similarity.
 *
 * @param {ArrayLike<number>} queryVec length >= dim
 * @param {Float32Array|ArrayLike<number>} vecs n * dim row-major vectors
 * @param {number} dim
 * @param {number} n
 * @returns {Float32Array} length n
 */
export function scoreChunks(queryVec, vecs, dim, n) {
  if (!queryVec || typeof queryVec.length !== "number") {
    throw new TypeError("scoreChunks: queryVec must be an array-like of numbers");
  }
  if (!vecs || typeof vecs.length !== "number") {
    throw new TypeError("scoreChunks: vecs must be an array-like of numbers");
  }
  const dimension = Number(dim);
  const count = Number(n);
  if (!Number.isInteger(dimension) || dimension <= 0) {
    throw new RangeError("scoreChunks: dim must be a positive integer");
  }
  if (!Number.isInteger(count) || count < 0) {
    throw new RangeError("scoreChunks: n must be a non-negative integer");
  }
  if (queryVec.length < dimension) {
    throw new RangeError("scoreChunks: queryVec is shorter than dim");
  }
  if (vecs.length < count * dimension) {
    throw new RangeError("scoreChunks: vecs is shorter than n * dim");
  }

  const scores = new Float32Array(count);
  for (let index = 0; index < count; index += 1) {
    const base = index * dimension;
    let sum = 0;
    for (let offset = 0; offset < dimension; offset += 1) {
      sum += queryVec[offset] * vecs[base + offset];
    }
    scores[index] = sum;
  }
  return scores;
}

/**
 * Collapse scored chunks to one entry per turn, keeping the best chunk (max
 * score; on a tie the first chunk wins) together with its char span, which is
 * the provenance the assembler needs to re-cut a natural paragraph.
 *
 * @param {Array<{chunk_id: number, turn_id: number, score: number,
 *   char_start: number, char_end: number, ntok?: number}>} chunks
 * @returns {Map<number, {score: number, chunk_id: number,
 *   char_start: number, char_end: number}>}
 */
export function aggregateByTurn(chunks) {
  if (!Array.isArray(chunks)) {
    throw new TypeError("aggregateByTurn: chunks must be an array");
  }
  const best = new Map();
  for (const chunk of chunks) {
    if (chunk === null || chunk === undefined || chunk.turn_id === null || chunk.turn_id === undefined) {
      continue;
    }
    const score = toScore(chunk.score);
    const current = best.get(chunk.turn_id);
    if (current === undefined || score > current.score) {
      best.set(chunk.turn_id, {
        score,
        chunk_id: chunk.chunk_id,
        char_start: chunk.char_start,
        char_end: chunk.char_end,
      });
    }
  }
  return best;
}

/**
 * Rerank an already-truncated candidate list with an injected cross-encoder.
 * Pure: the caller owns candidate selection, model loading, thresholds and
 * error fallback. Input order is the tie-break order unless `compareTie` says
 * otherwise.
 *
 * @param {object} options
 * @param {string} options.query
 * @param {Array<object>} options.candidates
 * @param {(item: object) => string} options.render
 * @param {(pairs: Array<[string, string]>) => number[] | Promise<number[]>} options.rerank
 * @param {number} [options.keep] candidates kept after reranking
 * @param {(left: object, right: object) => number} [options.compareTie]
 * @returns {Promise<Array<object & {rerankScore: number}>>}
 */
export async function rerankCandidates(options = {}) {
  const {
    query = "",
    candidates = [],
    render,
    rerank,
    keep = undefined,
    compareTie = null,
  } = options;
  if (!Array.isArray(candidates)) {
    throw new TypeError("rerankCandidates: candidates must be an array");
  }
  if (candidates.length === 0) {
    return [];
  }
  if (typeof render !== "function") {
    throw new TypeError("rerankCandidates: render must be a function");
  }
  if (typeof rerank !== "function") {
    throw new TypeError("rerankCandidates: rerank must be a function");
  }
  if (compareTie !== null && typeof compareTie !== "function") {
    throw new TypeError("rerankCandidates: compareTie must be a function or null");
  }

  const pairs = candidates.map((candidate) => [query, render(candidate)]);
  const scores = await rerank(pairs);
  if (!Array.isArray(scores) || scores.length !== pairs.length) {
    throw new TypeError("rerankCandidates: rerank must resolve to one score per pair");
  }

  const ranked = candidates.map((candidate, index) => ({
    candidate,
    index,
    rerankScore: toScore(scores[index]),
  }));
  ranked.sort((left, right) => {
    if (left.rerankScore !== right.rerankScore) {
      return left.rerankScore > right.rerankScore ? -1 : 1;
    }
    if (compareTie) {
      const tied = compareTie(left.candidate, right.candidate);
      if (tied !== 0) {
        return tied;
      }
    }
    return left.index - right.index;
  });

  const limit = Number(keep);
  const wanted = keep === undefined || keep === null || !Number.isFinite(limit)
    ? ranked.length
    : Math.max(0, Math.trunc(limit));
  return ranked.slice(0, wanted).map(({ candidate, rerankScore }) => ({ ...candidate, rerankScore }));
}

/**
 * Rerank the best `pool` turns by aggregate chunk score with the injected
 * cross-encoder and return them ordered by rerank score, descending.
 *
 * @param {object} options
 * @param {Array} options.chunks scored chunks (as stored per turn)
 * @param {Map|object} options.turnMeta turn_id -> turn row (needs `text`)
 * @param {number} [options.pool] turns passed to the reranker
 * @param {(pairs: Array<[string, string]>) => number[] | Promise<number[]>} options.rerank
 * @param {string} options.query
 * @param {number} [options.rerankMaxChars] chars of turn text shown to the reranker
 * @returns {Promise<Array<{turn_id: number, score: number,
 *   aggregate_score: number, chunk_id: number, char_start: number,
 *   char_end: number}>>}
 */
export async function rankTurns(options = {}) {
  const {
    chunks = [],
    turnMeta = null,
    pool = DEFAULT_POOL,
    rerank,
    query,
    rerankMaxChars = DEFAULT_RERANK_MAX_CHARS,
  } = options;
  if (typeof rerank !== "function") {
    throw new TypeError("rankTurns: rerank must be a function");
  }

  const turns = asTurnMap(turnMeta);
  const candidates = [];
  for (const [turnId, hit] of aggregateByTurn(chunks)) {
    const turn = mapGet(turns, turnId);
    // Without turn text the reranker cannot score the candidate.
    if (turn === undefined || turn === null || typeof turn.text !== "string") {
      continue;
    }
    candidates.push({ turnId, turn, hit });
  }
  candidates.sort((left, right) => right.hit.score - left.hit.score);

  const poolSize = Number.isFinite(Number(pool)) ? Math.max(0, Math.trunc(Number(pool))) : candidates.length;
  const top = candidates.slice(0, poolSize);
  if (top.length === 0) {
    return [];
  }

  const rerankChars = Math.max(0, Math.trunc(Number(rerankMaxChars) || 0));
  const pairs = top.map((candidate) => [query, candidate.turn.text.slice(0, rerankChars)]);
  const scores = await rerank(pairs);
  if (!Array.isArray(scores) || scores.length !== pairs.length) {
    throw new TypeError("rankTurns: rerank must resolve to one score per pair");
  }

  const ranked = top.map((candidate, index) => ({
    turn_id: candidate.turnId,
    score: toScore(scores[index]),
    aggregate_score: candidate.hit.score,
    chunk_id: candidate.hit.chunk_id,
    char_start: candidate.hit.char_start,
    char_end: candidate.hit.char_end,
  }));
  // Stable sort: ties keep the aggregate-score order.
  ranked.sort((left, right) => right.score - left.score);
  return ranked;
}

/**
 * Build the evidence items injected into the prompt. Each item is the turn
 * text re-cut to a natural paragraph around the best matching chunk.
 *
 * @param {object} options
 * @param {Array} options.ranked output of rankTurns (or the same shape)
 * @param {Map|object} options.turnMeta turn_id -> turn row
 * @param {Array} [options.chunks] scored chunks, used when a ranked entry does
 *   not carry its own char span
 * @param {number} [options.k] maximum number of items
 * @param {number} [options.maxCharsPerItem]
 * @returns {Array<{turn_id: number, harness: string, session_id: string,
 *   ts: number, project: string, score: number,
 *   span: {start: number, end: number}, text: string,
 *   truncated: boolean}>}
 */
export function assemble(options = {}) {
  const {
    ranked = [],
    turnMeta = null,
    chunks = [],
    k,
    maxCharsPerItem = DEFAULT_MAX_CHARS_PER_ITEM,
  } = options;
  if (!Array.isArray(ranked)) {
    throw new TypeError("assemble: ranked must be an array");
  }

  const turns = asTurnMap(turnMeta);
  const bestByTurn = aggregateByTurn(chunks);
  const wanted = k === undefined || k === null ? ranked.length : Math.max(0, Math.trunc(Number(k)) || 0);
  const itemLimit = Math.max(1, Math.trunc(Number(maxCharsPerItem) || 0));

  const items = [];
  for (const entry of ranked) {
    if (items.length >= wanted) {
      break;
    }
    const turn = mapGet(turns, entry.turn_id);
    if (turn === undefined || turn === null || typeof turn.text !== "string") {
      continue;
    }
    const provenance = provenanceFor(entry, bestByTurn);
    const span = snapToNatural(turn.text, provenance.char_start, provenance.char_end, {
      maxChars: itemLimit,
    });
    items.push({
      turn_id: entry.turn_id,
      harness: turn.harness,
      session_id: turn.session_id,
      ts: turn.ts,
      project: turn.project,
      score: entry.score,
      span: { start: span.start, end: span.end },
      text: span.text,
      truncated: span.truncated,
    });
  }
  return items;
}

function provenanceFor(entry, bestByTurn) {
  if (Number.isInteger(entry.char_start) && Number.isInteger(entry.char_end)) {
    return { char_start: entry.char_start, char_end: entry.char_end };
  }
  const hit = mapGet(bestByTurn, entry.turn_id);
  if (hit !== undefined) {
    return { char_start: hit.char_start, char_end: hit.char_end };
  }
  return { char_start: 0, char_end: 0 };
}

function asTurnMap(turnMeta) {
  if (turnMeta instanceof Map) {
    return turnMeta;
  }
  if (turnMeta !== null && typeof turnMeta === "object") {
    return new Map(Object.entries(turnMeta));
  }
  return new Map();
}

// Turn ids come from sqlite as numbers, but a caller may key the map by string;
// try the exact key first and both string/number forms after that.
function mapGet(map, key) {
  if (key === null || key === undefined) {
    return undefined;
  }
  const direct = map.get(key);
  if (direct !== undefined) {
    return direct;
  }
  const asString = map.get(String(key));
  if (asString !== undefined) {
    return asString;
  }
  if (typeof key === "string" && key.trim() !== "") {
    const numeric = Number(key);
    if (Number.isFinite(numeric)) {
      return map.get(numeric);
    }
  }
  return undefined;
}

function toScore(value) {
  const score = Number(value);
  return Number.isFinite(score) ? score : -Infinity;
}
// ---------------------------------------------------------------- dedupe
// Injected history repeats itself: the same passage exists as several rows (the
// user re-asks a question, a subagent relays the parent text, sessions get
// re-imported) and the top-k can land on two copies at once. Injected text is
// collapsed before it reaches the prompt.

/** FNV-1a: cheap stable hash for exact duplicate detection inside one batch. */
function fnv1a(text) {
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

/**
 * Drop exact and near-identical passages, keeping the input order (best first).
 * Exact = same text after whitespace normalization; near = 3-gram Jaccard above
 * the similarity threshold. Empty passages are dropped (they carry no evidence
 * and an empty block in the prompt only wastes space).
 *
 * Passages the session already saw in an earlier injection can be suppressed
 * with `avoidTexts`; that is what keeps a re-asked question from injecting the
 * same fork copy again on the next turn.
 *
 * @param {Array<{text?: string}>} items ranked passages
 * @param {{ k?: number, similarity?: number, avoidTexts?: Array<string> }} [options]
 * @returns {Array} up to k distinct passages
 */
export function dedupeItems(items, options = {}) {
  if (!Array.isArray(items)) throw new TypeError("dedupeItems: items must be an array");
  const { k = Number.POSITIVE_INFINITY, similarity = 0.9, avoidTexts = [] } = options;
  const wanted = Number.isFinite(k) ? Math.max(0, Math.trunc(k)) : Number.POSITIVE_INFINITY;
  const out = [];
  const seen = new Set();
  const keptShingles = [];
  const avoided = [];
  for (const text of Array.isArray(avoidTexts) ? avoidTexts : []) {
    const normalized = normalizeText(text);
    if (normalized) avoided.push(shingles(normalized));
  }
  for (const item of items) {
    if (out.length >= wanted) break;
    const text = normalizeText(item?.text);
    if (text === "") continue;
    const hash = fnv1a(text);
    if (seen.has(hash)) continue;
    const shingleSet = shingles(text);
    if (keptShingles.some((kept) => jaccard(kept, shingleSet) >= similarity)) continue;
    if (avoided.some((kept) => jaccard(kept, shingleSet) >= similarity)) continue;
    seen.add(hash);
    keptShingles.push(shingleSet);
    out.push(item);
  }
  return out;
}

/**
 * Drop passages the session already saw, preserving input order. This is the
 * cross-turn anti-repeat filter, not display dedupe: exact/near duplicates
 * among fresh candidates are handled once after every layer has been selected.
 */
export function filterAvoidedTexts(items, { similarity = 0.9, avoidTexts = [] } = {}) {
  if (!Array.isArray(items)) throw new TypeError("filterAvoidedTexts: items must be an array");
  const avoided = [];
  for (const text of Array.isArray(avoidTexts) ? avoidTexts : []) {
    const normalized = normalizeText(text);
    if (normalized) avoided.push(shingles(normalized));
  }
  return items.filter((item) => {
    const text = normalizeText(item?.text);
    if (text === "") return false;
    const shingleSet = shingles(text);
    return !avoided.some((kept) => jaccard(kept, shingleSet) >= similarity);
  });
}
// ---------------------------------------------------------------- low signal
// A turn that only says "继续" and got no substantive reply carries no evidence:
// it is the user's own prompt echoed back, and injecting it can only crowd out
// real hits. A continuation-only prompt is worse still -- it has no retrieval
// intent at all, so automatic recall is skipped for it.

const CONTINUATION = /^(?:(?:继续|接着|继续吧|往下|下一个|下一步|收到|go on|continue|ok|okay|好|好的|可以|行|嗯|嗯嗯|是的|对)[\s。.!！?？,，~～]*|(?:嗯|哦|啊|哈|呵|额|呃|唔)+)$/i;

/** True when the prompt itself carries no retrieval intent ("继续", "ok", ...). */
export function isLowSignalQuery(query) {
  const text = normalizeText(query);
  if (text.length === 0) return true;
  if (CONTINUATION.test(text)) return true;
  return text.length <= 3;
}

/**
 * True for a turn whose text is essentially the user's prompt: no assistant
 * reply to speak of. Defaults match the corpus: 332 of 10.6k turns are such
 * fragments ("继续" rows with an empty reply), while a short prompt followed by
 * a real answer stays useful and is kept.
 *
 * @param {{ userChars?: number, asstChars?: number }|null} turn
 * @param {{ maxUserChars?: number, maxAsstChars?: number }} [options]
 */
export function isLowInformationTurn(turn, options = {}) {
  const { maxUserChars = 40, maxAsstChars = 20 } = options;
  const userChars = Number(turn?.userChars ?? 0);
  const asstChars = Number(turn?.asstChars ?? 0);
  return userChars <= maxUserChars && asstChars <= maxAsstChars;
}

/**
 * True when a recalled passage is just the prompt handed back (the whole
 * passage is the prompt plus a few characters). Same-session prompts are already
 * excluded by turn key; this catches the same words in an older session.
 */
export function isPromptEcho(text, query) {
  const passage = normalizeText(text);
  const prompt = normalizeText(query);
  if (prompt === "" || passage === "") return false;
  return passage.length <= prompt.length + 20 && passage.includes(prompt);
}
