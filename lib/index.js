import path from "node:path";
import { defineTool } from "@deepseek-ai/dsh-tools";
import { Embedder, Reranker, SharedTokenizer, memSnapshot } from "./engine.mjs";
import { callLlmText } from "./aux-llm.mjs";
import { createPreStepHandler } from "./injection.mjs";
import { Config, normalizeConfig } from "./config.mjs";
import { chunkPendingTurns, embedPendingChunks } from "./indexer.mjs";
import { DistillEngine, distillCursorTarget, planDistillRun } from "./distill.mjs";
import { dayOf, maybeRedact, renderToolKnowledge, textOf, workspaceTag } from "./format.mjs";
import { recordKnowledgeLike, recordKnowledgeReview, startupKnowledge as selectStartupKnowledge } from "./knowledge-feedback.mjs";
import { forgetKnowledgeBySourceTurns, rerankKnowledge, searchKnowledge } from "./knowledge.mjs";
import { REVIEW_MAX_TOKENS, reviewCandidates, selectReviewRoute } from "./review.mjs";
import { assemble, dedupeItems, isLowInformationTurn, isPromptEcho, rankTurns } from "./retrieval.mjs";
import { isRewindMarker, recentConversation, userMessagesInRange } from "./session-state.mjs";
import { createUsageReader, registerPanelRoute } from "./panel.mjs";
import {
  getMeta,
  loadIndex,
  loadVectors,
  markTurnsForgotten,
  markTurnsRewound,
  maxVecIndex,
  openStore,
  putTurn,
  setDistillCursor,
  sha1,
  turnMetaByIds,
} from "./store.mjs";

/**
 * Local memory plugin: keeps an append-only copy of the harness history, indexes
 * 256-token windows with a small embedding model, and serves two channels -- an
 * automatic per-turn injection and the manual memory_search tool.
 *
 * @module rag-mem
 */
export const name = "memory";
export const inject = ["tools", "agents", "llm", "systemPrompt"];
export { Config };

function nChars(text) {
  return Array.from(text).length;
}

function renderToolItems(items, redact) {
  if (items.length === 0) return "no matching history";
  return items.map((it, i) => {
    const where = [it.harness, it.project].filter(Boolean).join(" / ");
    return "[" + (i + 1) + "] " + dayOf(it.ts) + " " + where + "\n" + maybeRedact(it.text, redact);
  }).join("\n\n");
}

/** A memory backend must never keep the harness from booting. */
async function apply(ctx, config = {}) {
  try {
    const cfg = normalizeConfig(config);
    if (Number(cfg.designVersion) === 2) {
      // v2 lives behind its own entry so legacy tests and profiles keep the
      // reviewed pipeline. Both paths share schema, capture and L0 storage.
      const { startV2 } = await import("./v2/plugin.mjs");
      await startV2(ctx, cfg);
    } else {
      await start(ctx, config);
    }
  } catch (err) {
    ctx.logger?.warn?.("memory disabled: " + err.message);
  }
}

async function start(ctx, config = {}) {
  const cfg = normalizeConfig(config);
  cfg.embedDir = cfg.embedDir || path.join(cfg.modelsDir, "hs-embed-1-onnx");
  cfg.rerankDir = cfg.rerankDir || path.join(cfg.modelsDir, "hs-rerank-1");
  // Knowledge atoms store the checkpoint directory they were embedded with; a
  // model switch makes old atoms unrankable until script re-embedding runs.
  const embedVer = path.basename(cfg.embedDir);
  // The store reports a legacy database whose active-hash guard could not be
  // installed; surface it on the plugin logger instead of a silent skip.
  const db = openStore(path.join(cfg.storageDir, "memory.db"), { warn: (message) => ctx.logger?.warn?.(message) });
  registerPanelRoute(ctx, { db, cfg, embedVer, usageReader: createUsageReader() });
  const tokenizer = new SharedTokenizer(path.join(cfg.embedDir, "tokenizer.json"));
  const warned = new Set();
  const warnOnce = (key, message) => {
    if (warned.has(key)) return;
    warned.add(key);
    ctx.logger?.warn?.(message);
  };
  let embedder = null;
  let embedderLoading = null;
  let reranker = null;
  let rerankerLoading = null;
  let warmup = null;
  let index = null;
  let indexing = false;
  let indexerRun = null;
  const pendingTurns = new Map();

  const vecPathOf = (ver) => path.join(cfg.storageDir, "vectors-" + ver + ".f32");

  // Cache the in-flight load, not the half-initialized instance: a concurrent
  // pre-step and timer must not both construct model sessions, and a failed load
  // must not leave a broken object cached for the life of the process.
  async function ensureEmbedder() {
    if (embedder) return embedder;
    if (!embedderLoading) {
      embedderLoading = (async () => {
        const instance = new Embedder({ modelDir: cfg.embedDir, pooling: "mean", maxTokens: 256, batchSize: 8, threads: cfg.threads, tokenizer });
        await instance.load();
        embedder = instance;
        ctx.logger?.info?.("memory: embedder ready " + JSON.stringify({ timings: instance.timings, mem: memSnapshot() }));
        return instance;
      })();
      embedderLoading.catch(() => {}).finally(() => { embedderLoading = null; });
    }
    return embedderLoading;
  }

  async function ensureReranker() {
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
        ctx.logger?.info?.("memory: reranker ready " + JSON.stringify({ timings: instance.timings, mem: memSnapshot() }));
        return instance;
      })();
      rerankerLoading.catch(() => {}).finally(() => { rerankerLoading = null; });
    }
    return rerankerLoading;
  }

  // The index is a flat scan: chunk rows plus one vector row each. Turn text is
  // deliberately NOT loaded here -- only the pool that survives aggregation needs
  // it, so a 24 M-char corpus costs a few hundred KB instead of hundreds of MB.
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
    ctx.logger?.info?.("memory: index loaded " + JSON.stringify({ rows: rows.length, dim, mem: memSnapshot() }));
    return index;
  }

  // Aggregate dense scores to one row per turn without mutating the cached index:
  // the previous shape wrote a score field into shared chunk objects, which was
  // only safe because nothing awaited between scoring and aggregation.
  function aggregateScores(idx, queryVec) {
    const { rows, vecs, dim } = idx;
    const best = new Map();
    for (let i = 0; i < rows.length; i++) {
      const row = rows[i];
      const base = row.vec_index * dim;
      let score = 0;
      for (let d = 0; d < dim; d++) score += queryVec[d] * vecs[base + d];
      const current = best.get(row.turn_id);
      if (current === undefined || score > current.score) {
        best.set(row.turn_id, { score, chunk_id: row.chunk_id, char_start: row.char_start, char_end: row.char_end });
      }
    }
    return best;
  }

  function runIndexer(chunkBudget = 2000, embedBudget = 64) {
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

  // A failed warmup must not poison the process: reset the promise so the next
  // pre-step or tool call retries instead of awaiting a permanently rejected
  // promise.
  function warm() {
    if (!warmup) {
      warmup = (async () => {
        await ensureEmbedder();
        await runIndexer(2000, 64);
      })();
      warmup.catch(() => { warmup = null; });
    }
    return warmup;
  }

  // Distillation: background LLM calls that turn recent turns into knowledge
  // atoms. Extraction runs on the session's own model route but never appends a
  // message to the session; the reconciliation call sees only candidates and
  // their nearest atoms, i.e. a genuinely fresh context. Results live solely in
  // the plugin's SQLite (knowledge + knowledge_audit).
  const distillState = { running: null, controller: null };

  async function callDistillLlm({ route, system, prompt, maxTokens, signal, sessionId }) {
    return callLlmText({
      llm: ctx.llm,
      route,
      system,
      prompt,
      maxTokens,
      timeoutMs: cfg.distillTimeoutMs,
      signal,
      sessionId,
      sourceKind: "rag-mem-distill",
      timeoutMessage: "distillation timeout",
      abortedMessage: "distillation aborted",
    });
  }

  function knowledgeScopesFor(session) {
    const scope = workspaceTag(session?.header?.cwd ?? session?.cwd) || "global";
    return [...new Set([scope, "global"])];
  }

  function reviewRouteFor(agent, modelSelection = null) {
    return selectReviewRoute({
      distillProvider: cfg.distillProvider,
      distillModel: cfg.distillModel,
      modelSelection,
      log: agent?.session?.log,
    });
  }

  // One auxiliary review for a batch of candidates. The reviewer shares the
  // distillation route/model (fast and cheap); its input/output never enters the
  // main session. Review history is persisted here; likes are recorded by the
  // caller only for atoms that survive the final return/injection budget, so a
  // dropped candidate cannot seed the startup ranking.
  async function reviewForKnowledge({ agent, query, candidates, source, contextLog = null, sessionId = null, modelSelection = null, signal = null }) {
    const route = reviewRouteFor(agent, modelSelection);
    if (!route) throw new Error("knowledge review route unavailable");
    const contextText = recentConversation(contextLog ?? agent?.session?.log, {
      turns: cfg.reviewContextTurns,
      maxChars: 1600,
    });
    const reviewed = await reviewCandidates({
      query,
      contextText,
      candidates,
      maxTokens: REVIEW_MAX_TOKENS,
      callLlm: async ({ system, prompt, maxTokens }) => callLlmText({
        llm: ctx.llm,
        route: {
          ...route,
          ...(cfg.reviewReasoningEffort ? { reasoningEffort: cfg.reviewReasoningEffort } : {}),
        },
        system,
        prompt,
        maxTokens,
        timeoutMs: cfg.reviewTimeoutMs,
        signal,
        sessionId,
        sourceKind: "rag-mem-review",
        timeoutMessage: "knowledge review timeout",
        abortedMessage: "knowledge review aborted",
      }),
    });
    const sid = sessionId == null ? null : String(sessionId);
    try {
      for (const [id, label] of reviewed.labels) {
        recordKnowledgeReview(db, { knowledgeId: id, sessionId: sid, source, label, query, model: route.model });
      }
    } catch (err) {
      // Feedback is valuable but never worth failing the review/injection path.
      ctx.logger?.warn?.("memory feedback persistence failed: " + err.message);
    }
    return reviewed;
  }

  /** Record likes for the reviewed atoms actually returned or injected this time. */
  function recordReviewLikes(items, { source = "manual", sessionId = null } = {}) {
    const sid = sessionId == null ? null : String(sessionId);
    try {
      for (const item of items) {
        if (item.reviewLabel !== "relevant_useful") continue;
        recordKnowledgeLike(db, { knowledgeId: item.id, sessionId: sid, source });
      }
    } catch (err) {
      ctx.logger?.warn?.("memory like persistence failed: " + err.message);
    }
  }

  function maybeScheduleDistill(session, sid) {
    if (!cfg.distillEnabled) return;
    if (!ctx.llm || typeof ctx.llm.prepareCall !== "function") {
      warnOnce("distill-llm", "memory: llm service unavailable; knowledge distillation disabled");
      return;
    }
    if (distillState.running) return;
    try {
      const plan = planDistillRun({
        db,
        config: cfg,
        session,
        sessionId: sid,
        scopeFallback: workspaceTag(session.header?.cwd ?? session.cwd) || "global",
      });
      if (!plan) return;
      if (plan.skipped) {
        warnOnce("distill-route", "memory: no model route recorded yet; skipping distillation");
        return;
      }
      const { turns, route, scope, budgetWarning } = plan;
      if (budgetWarning) warnOnce("distill-budget", "memory: " + budgetWarning);
      const controller = new AbortController();
      distillState.controller = controller;
      const engine = new DistillEngine({
        db,
        config: {
          maxChars: cfg.distillMaxChars,
          maxFacts: cfg.distillMaxFacts,
          neighbors: cfg.distillNeighbors,
          retries: cfg.distillRetries,
          embedVer,
          model: route.model,
          extractMaxTokens: cfg.distillExtractMaxTokens,
          decideMaxTokens: cfg.distillDecideMaxTokens,
        },
        logger: ctx.logger,
        callLlm: (request) => callDistillLlm({ ...request, route, sessionId: sid, signal: controller.signal }),
        embed: async (texts) => {
          const instance = await ensureEmbedder();
          const embedded = await instance.embed(texts);
          return embedded.map((entry) => entry.vec);
        },
      });
      distillState.running = (async () => {
        try {
          const result = await engine.run({ sessionId: sid, scope, turns });
          // The cursor follows the window that actually reached the prompt, not
          // the end of the planned window: a tight budget leaves newer turns
          // pending. Terminal skips covered their window; transient failures do
          // not move the cursor, so the next turn retries the same evidence.
          const cursorTarget = distillCursorTarget(result);
          if (cursorTarget != null) setDistillCursor(db, sid, cursorTarget);
          if (result.skipped) {
            if (result.skipped !== "no-facts" && result.skipped !== "window-too-small") {
              warnOnce("distill-" + result.skipped, "memory: distillation skipped (" + result.skipped + "): " + String(result.error ?? ""));
            }
          } else {
            ctx.logger?.info?.("memory: distilled knowledge " + JSON.stringify({ session: sid, facts: result.facts, added: result.added, updated: result.updated, deleted: result.deleted, noop: result.noop, attempts: result.attempts }));
          }
        } catch (err) {
          ctx.logger?.warn?.("memory distillation failed: " + err.message);
        } finally {
          distillState.running = null;
          distillState.controller = null;
        }
      })();
    } catch (err) {
      ctx.logger?.warn?.("memory distillation scheduling failed: " + err.message);
    }
  }

  // Recall: dense scores over every chunk, max per turn, keep a pool of distinct
  // turns, rerank the pool, then assemble natural passages. Session/skip and
  // information filters run before the pool is cut so a skipped hit cannot eat
  // the k budget. The pass avoids turns (and, when supplied, texts) the session
  // already served, which is what keeps a fork copy of the same prompt from being
  // injected on the next turn.
  async function search(query, k, withRerank = true, options = {}) {
    const {
      excludeSessionId = null,
      skipTurnIds = null,
      avoidTexts = [],
      echoQuery = query,
      similarity = 0.9,
      queryVec = null,
    } = options;
    await warm();
    const idx = await ensureIndex();
    if (!idx) return [];
    const emb = await ensureEmbedder();
    let vector = queryVec;
    if (!vector) {
      const [embedded] = await emb.embed([query]);
      vector = embedded.vec;
    }
    if (vector.length !== idx.dim) {
      throw new Error("embedding dimension " + vector.length + " does not match index dim " + idx.dim + "; rebuild the index");
    }
    const byTurn = aggregateScores(idx, vector);
    const ordered = [...byTurn.entries()].sort((a, b) => b[1].score - a[1].score);
    if (ordered.length === 0) return [];
    // Fetch metadata in windows until the pool is full; fetching only the first
    // 60 and filtering afterwards made a dense single-session slice able to empty
    // the pool.
    const windowSize = 200;
    const candidates = [];
    const poolMeta = new Map();
    for (let start = 0; start < ordered.length && candidates.length < cfg.pool; start += windowSize) {
      const batch = ordered.slice(start, start + windowSize);
      const turnMeta = turnMetaByIds(db, batch.map(([turnId]) => turnId));
      for (const [turnId, hit] of batch) {
        const meta = turnMeta.get(turnId);
        if (!meta) continue;
        // the current conversation is already in front of the model
        if (excludeSessionId && meta.session_id === excludeSessionId) continue;
        if (skipTurnIds && skipTurnIds.has(turnId)) continue;
        // "继续" with no reply is the prompt echoed back, not evidence
        if (isLowInformationTurn({ userChars: meta.user_chars, asstChars: meta.asst_chars })) continue;
        candidates.push([turnId, hit]);
        poolMeta.set(turnId, meta);
        if (candidates.length >= cfg.pool) break;
      }
    }
    if (candidates.length === 0) return [];
    const poolChunks = candidates.map(([turnId, hit]) => ({ chunk_id: hit.chunk_id, turn_id: turnId, score: hit.score, char_start: hit.char_start, char_end: hit.char_end }));
    const rerank = withRerank ? async (pairs) => (await ensureReranker()).score(pairs) : async (pairs) => pairs.map(() => 0);
    const ranked = await rankTurns({ chunks: poolChunks, turnMeta: poolMeta, pool: cfg.pool, rerank, query, rerankMaxChars: cfg.rerankMaxChars });
    const assembled = assemble({ ranked, turnMeta: poolMeta, chunks: poolChunks, k: ranked.length, maxCharsPerItem: cfg.maxCharsPerItem });
    // drop passages that are just this prompt handed back, then collapse
    // identical and near-identical ones; k is filled from the rest of the pool
    const fresh = assembled.filter((item) => !isPromptEcho(item.text, echoQuery));
    return dedupeItems(fresh, { k, similarity, avoidTexts });
  }

  ctx.tools.register(defineTool({
    name: "memory_search",
    description: [
      "Search this machine's earlier harness history (previous pi/opencode/dsh sessions) and this workspace's distilled knowledge.",
      "Returns exact history passages and reviewed knowledge atoms; the two sections have separate ids and scores.",
      "Use it when the user refers to earlier work, decisions, files or incidents that are no longer in the current context, or asks what was done about something before.",
      "Pass a natural-language question or a description of that earlier work as the query; k defaults to 5.",
    ].join(" "),
    parameters: {
      query: { type: "string", required: true, description: "What to look for, phrased as a question or a description of the earlier work." },
      k: { type: "number", description: "How many passages and knowledge atoms to return. Defaults to 5, capped at 10." },
    },
    output: {
      schema: {
        type: "object",
        additionalProperties: false,
        properties: {
          items: {
            type: "array",
            required: true,
            description: "Matched history passages, best first.",
            items: { type: "object", additionalProperties: false, properties: { turn_id: { type: "number", required: true }, harness: { type: "string", required: true }, session_id: { type: "string", required: true }, ts: { type: "number" }, project: { type: "string" }, text: { type: "string", required: true }, truncated: { type: "boolean" }, score: { type: "number" } } },
          },
          knowledge: {
            type: "array",
            required: true,
            description: "Reviewed knowledge atoms for this workspace, best first.",
            items: { type: "object", additionalProperties: false, properties: { id: { type: "string", required: true }, text: { type: "string", required: true }, type: { type: "string", required: true }, context: { type: "string" }, importance: { type: "number" }, score: { type: "number" }, created_at: { type: "number" }, updated_at: { type: "number" } } },
          },
        },
      },
      render: (_args, value) => {
        const parts = [];
        if (value.items.length > 0) parts.push(renderToolItems(value.items, cfg.redact));
        else parts.push("no matching history");
        if (value.knowledge.length > 0) parts.push(renderToolKnowledge(value.knowledge, cfg.redact));
        return [{ type: "text", text: parts.join("\n\n") }];
      },
      // Tool-private, durable, never model-visible: the harness persists this on
      // tool/result (or tool/ptc-dispatch), which is how auto-injection later
      // knows which passages and atoms the model already asked for.
      presentationMeta: (_args, value) => ({ turns: value.items.map((it) => it.turn_id), knowledge: value.knowledge.map((it) => it.id) }),
    },
    async execute(args, exec = null) {
      const k = Math.min(10, Math.max(1, Number(args.k ?? 5)));
      const query = String(args.query);
      const agent = exec?.agent ?? null;
      // Explicit requests are never filtered by what auto-injection did; the
      // reverse direction (auto avoiding what the tool served) is reconstructed
      // from the persisted tool metadata above. Knowledge is reviewed here just
      // like the automatic channel, but the raw results bypass the reviewer.
      let queryVec = null;
      let knowledge = [];
      if (agent) {
        try {
          const embedder = await ensureEmbedder();
          const [embedded] = await embedder.embed([query]);
          queryVec = embedded.vec;
          const candidateLimit = Math.min(50, Math.max(10, k * 3));
          const candidates = searchKnowledge(db, {
            queryVec,
            scopes: knowledgeScopesFor(agent.session),
            embedVer,
            k: candidateLimit,
          }).filter((it) => (Number(cfg.knowledgeMinScore) || 0) <= 0 || (it.score ?? 0) >= cfg.knowledgeMinScore);
          if (candidates.length > 0) {
            const ranked = await rerankKnowledge({
              query,
              items: candidates,
              limit: candidateLimit,
              enabled: cfg.knowledgeRerank,
              rerank: async (pairs) => {
                const reranker = await ensureReranker();
                const scores = await reranker.score(pairs);
                return pairs.map((_, index) => Number(scores[index]) || 0);
              },
              logger: ctx.logger,
            });
            const reviewed = await reviewForKnowledge({
              agent,
              query,
              candidates: ranked,
              source: "manual",
              contextLog: agent?.session?.log,
              sessionId: agent?.session?.id,
              signal: exec?.signal ?? null,
            });
            knowledge = reviewed.approved.slice(0, k);
          }
        } catch (err) {
          warnOnce("manual-knowledge", "memory: manual knowledge review unavailable: " + err.message);
          knowledge = [];
        }
      }
      let items = [];
      try {
        items = await search(query, k, true, { queryVec });
      } catch (err) {
        // The automatic channel already degrades to an empty raw section; the
        // tool should do the same instead of failing the whole call (and making
        // the reviewed knowledge it already found unusable).
        warnOnce("manual-raw", "memory: raw recall unavailable: " + err.message);
      }
      // Likes are recorded only after the result is actually assembled: a raw
      // search failure must not leave likes for atoms the model never saw.
      if (knowledge.length > 0) recordReviewLikes(knowledge, { source: "manual", sessionId: agent?.session?.id });
      return {
        items: items.map((it) => {
          const item = { turn_id: it.turn_id, harness: it.harness, session_id: it.session_id, text: maybeRedact(it.text, cfg.redact), truncated: !!it.truncated };
          // An undefined field fails dsh's lossless-JSON validation for the whole
          // result, so optional fields are omitted instead of set to undefined.
          if (it.ts !== null && it.ts !== undefined && Number.isFinite(Number(it.ts))) item.ts = Number(it.ts);
          if (it.project !== null && it.project !== undefined) item.project = String(it.project);
          if (Number.isFinite(Number(it.score))) item.score = Number(it.score);
          return item;
        }),
        knowledge: knowledge.map((it) => {
          const item = { id: String(it.id), text: maybeRedact(it.text, cfg.redact), type: String(it.type) };
          if (it.context !== null && it.context !== undefined) item.context = maybeRedact(String(it.context), cfg.redact);
          if (Number.isFinite(Number(it.importance))) item.importance = Number(it.importance);
          const score = Number(it.rerankScore ?? it.score);
          if (Number.isFinite(score)) item.score = score;
          if (Number.isFinite(Number(it.createdAt))) item.created_at = Number(it.createdAt);
          if (Number.isFinite(Number(it.updatedAt))) item.updated_at = Number(it.updatedAt);
          return item;
        }),
      };
    },
  }));

  ctx.tools.register(defineTool({
    name: "memory_forget",
    description: "Remove one history passage and its derived knowledge atoms from memory. Use only when the user explicitly asks to forget or delete a saved memory; pass the turn_id returned by memory_search. The raw row is soft-deleted; atoms whose source_turns include the turn are hard-deleted. A missing turn id is a no-op, and atoms last updated before that turn are treated as unrelated rowid reuse.",
    parameters: {
      turn_id: { type: "number", required: true, description: "turn_id of the passage to forget (from memory_search)." },
    },
    output: {
      schema: {
        type: "object",
        additionalProperties: false,
        properties: {
          turn_id: { type: "number", required: true },
          forgotten: { type: "boolean", required: true },
          already_forgotten: { type: "boolean", required: true },
        },
      },
      render: (_args, value) => [{
        type: "text",
        text: value.forgotten
          ? "forgotten turn " + value.turn_id
          : value.already_forgotten
            ? "turn " + value.turn_id + " was already forgotten"
            : "no such turn " + value.turn_id,
      }],
    },
    async execute(args) {
      const requested = Number(args.turn_id);
      const valid = Number.isInteger(requested) && requested > 0;
      // Read the row before it is marked: its start time distinguishes the turn
      // from a later turn that recycled the same rowid.
      const targetRow = valid ? db.prepare("SELECT ts, state FROM turn WHERE id = ?").get(requested) : null;
      const targetTs = targetRow?.ts == null ? null : Number(targetRow.ts);
      const forgotten = valid ? markTurnsForgotten(db, [requested]) > 0 : false;
      // Knowledge cleanup is tied to a raw row that exists. A stale/recycled id
      // must not delete atoms. An already-forgotten row is retried: the previous
      // cleanup may have failed after the raw state was committed.
      if (forgotten || targetRow?.state === "forgotten") {
        try {
          const atoms = forgetKnowledgeBySourceTurns(db, [requested], {
            sourceTurnTs: targetTs,
            onSkip: () => warnOnce("forget-rowid-reuse", "memory: skipped knowledge atom(s) last updated before a recycled turn id"),
          });
          if (atoms > 0) ctx.logger?.info?.("memory: forgot " + atoms + " derived knowledge atom(s) for turn " + requested);
        } catch (err) {
          // Raw forgetting already committed; a knowledge cleanup failure must
          // not turn a successful privacy request into an error response.
          ctx.logger?.warn?.("memory: knowledge cleanup for turn " + requested + " failed: " + err.message);
        }
      }
      if (forgotten) index = null;
      return { turn_id: valid ? requested : 0, forgotten, already_forgotten: targetRow?.state === "forgotten" };
    },
  }));

  // capture: append-only copy of every turn
  // Event payloads live in event.data; only conversational user sources open a
  // turn (dsh also injects runtime-context, skill catalogs and similar user-role
  // messages that must not split one). A turn/start..turn/end span is not one
  // turn: it may carry several conversational user messages, so a new user
  // message flushes the open row and assistant texts in between belong to it.
  const CONVERSATIONAL = new Set(["user", "agent-message"]);
  const sessionSeq = new Map();
  const retryTurns = new Map();
  const retryTimers = new Map();
  const nextSeq = (sid) => {
    if (!sessionSeq.has(sid)) {
      const row = db.prepare("SELECT COALESCE(MAX(seq), 0) AS m FROM turn WHERE harness = 'dsh' AND session_id = ?").get(sid);
      sessionSeq.set(sid, Number(row?.m ?? 0));
    }
    const seq = sessionSeq.get(sid) + 1;
    sessionSeq.set(sid, seq);
    return seq;
  };
  const writeState = (session, sid, state) => {
    const userText = state.user.trim();
    const asstText = state.asst.join("\n\n").trim();
    const text = [userText, asstText].filter(Boolean).join("\n\n");
    if (!text) return true;
    let seq = null;
    try {
      seq = nextSeq(sid);
      // the workspace tag keys off the session header, which the store fills from the cwd
      const cwd = session.header?.cwd ?? session.cwd ?? null;
      putTurn(db, { harness: "dsh", session_id: sid, turn_key: state.key ?? "turn-" + seq, seq, project: workspaceTag(cwd), cwd, ts: state.ts ?? Date.now(), user_text: userText, asst_text: asstText, text, chars: nChars(text), hash: sha1(text) });
      return true;
    } catch (err) {
      if (seq != null) sessionSeq.set(sid, seq - 1);
      ctx.logger?.warn?.("memory capture failed: " + sid + "/" + (state.key ?? seq ?? "?") + ": " + err.message);
      return false;
    }
  };
  const scheduleRetry = (session, sid) => {
    if (disposed || retryTimers.has(sid)) return;
    const retryTimer = setTimeout(() => {
      retryTimers.delete(sid);
      drainRetries(session, sid);
    }, 1000);
    retryTimer.unref?.();
    retryTimers.set(sid, retryTimer);
  };
  const drainRetries = (session, sid) => {
    if (disposed) return;
    const queue = retryTurns.get(sid);
    if (!queue || queue.length === 0) {
      retryTurns.delete(sid);
      return;
    }
    while (queue.length > 0) {
      if (!writeState(queue[0].session, sid, queue[0].state)) {
        scheduleRetry(queue[0].session, sid);
        return;
      }
      queue.shift();
    }
    retryTurns.delete(sid);
  };
  const flush = (session, sid) => {
    const state = pendingTurns.get(sid);
    if (!state) return false;
    pendingTurns.delete(sid);
    if (writeState(session, sid, state)) return true;
    const queue = retryTurns.get(sid) ?? [];
    queue.push({ session, state });
    retryTurns.set(sid, queue);
    scheduleRetry(session, sid);
    return false;
  };
  ctx.on("session/event", (session, event) => {
    if (!event || typeof event.type !== "string") return;
    // A subagent conversation is a delegated task window; capturing it fills the
    // archive with prompts the user never wrote and seeds five passages per
    // delegation.
    if (!cfg.captureSubagents && session.header?.origin === "subagent") return;
    const sid = String(session.id ?? "unknown");
    // Rewind is an appended user/message with a replace surface op, not a log
    // truncation. Mark the turns in the replaced range so retracted branches stop
    // being recallable; the raw text stays in the archive.
    if (isRewindMarker(event)) {
      const keys = userMessagesInRange(session.log, event.surfaceOp.startSeq, event.surfaceOp.endSeq, CONVERSATIONAL);
      if (keys.length > 0) {
        try {
          markTurnsRewound(db, "dsh", sid, keys);
          index = null;
        } catch (err) {
          ctx.logger?.warn?.("memory rewind failed: " + sid + ": " + err.message);
        }
      }
      return;
    }
    if (event.type === "turn/end") {
      flush(session, sid);
      drainRetries(session, sid);
      // Background knowledge distillation runs off this turn boundary; it never
      // blocks the turn and never writes into the session.
      maybeScheduleDistill(session, sid);
      return;
    }
    if (event.type === "user/message") {
      const msg = event.data;
      if (!CONVERSATIONAL.has(msg?.source?.kind)) return;
      const text = textOf(msg).trim();
      if (!text) return;
      flush(session, sid);
      pendingTurns.set(sid, { key: msg.id ?? null, user: text, asst: [], ts: event.time ?? null });
      return;
    }
    if (event.type === "assistant/message") {
      const state = pendingTurns.get(sid);
      if (!state) return;
      const text = textOf(event.data?.message);
      if (text) state.asst.push(text);
    }
  });

  if (cfg.autoInject) {
    ctx.on("agent/pre-step", createPreStepHandler({
      name,
      cfg,
      logger: ctx.logger,
      warnOnce,
      db,
      embedVer,
      warm,
      ensureEmbedder,
      ensureReranker,
      search,
      reviewKnowledge: async ({ agent, query, candidates, source, contextLog, modelSelection, signal }) => {
        const reviewed = await reviewForKnowledge({
          agent,
          query,
          candidates,
          source,
          contextLog,
          sessionId: agent?.session?.id,
          modelSelection,
          signal,
        });
        return reviewed.approved;
      },
      recordKnowledgeLikes: (items, { source, sessionId }) => recordReviewLikes(items, { source, sessionId }),
      startupKnowledge: async ({ scopes, limit }) => selectStartupKnowledge(db, {
        scopes,
        limit,
        halfLifeDays: cfg.likeHalfLifeDays,
      }),
    }), { prepend: true });
  }

  const timer = setInterval(() => { void runIndexer(500, 64); }, 30_000);
  timer.unref?.();
  // Let an in-flight batch finish before closing the DB and the model sessions;
  // otherwise teardown can land between the vector append and the row commit.
  // cordis v4 has no "dispose" event, so cleanup has to be an effect; it must be
  // idempotent because a reload can reach it more than once.
  let disposed = false;
  const cleanup = async () => {
    if (disposed) return;
    disposed = true;
    clearInterval(timer);
    for (const retryTimer of retryTimers.values()) clearTimeout(retryTimer);
    retryTimers.clear();
    distillState.controller?.abort(new Error("disposing"));
    await distillState.running?.catch(() => {});
    // warm() may create the indexer run that is not yet assigned to indexerRun;
    // waiting for it first prevents an index batch from starting after close().
    await warmup?.catch(() => {});
    await indexerRun?.catch(() => {});
    // Manual searches may be loading a model while dispose runs; await those
    // in-flight loads so their instances are released instead of leaking.
    await embedderLoading?.catch(() => {});
    await rerankerLoading?.catch(() => {});
    embedder?.release();
    reranker?.release();
    db.close();
  };
  ctx.effect(() => cleanup);

  void warm().catch((err) => ctx.logger?.warn?.(
    "memory warmup failed (" + cfg.embedDir + ", " + cfg.rerankDir + "): " + err.message,
  ));
}

export { apply };
