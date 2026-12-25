// v2 plugin wiring. Legacy (designVersion=1) stays in lib/index.js; this file is
// loaded only when designVersion=2. It shares capture/L0/indexing with legacy
// semantics but replaces review, likes and startup knowledge with the v2
// distill -> L1 maintenance -> core pipeline.
import path from "node:path";
import { defineTool } from "@deepseek-ai/dsh-tools";
import { rerankCandidates } from "../retrieval.mjs";
import { isRewindMarker, userMessagesInRange } from "../session-state.mjs";
import { maybeRedact, textOf, workspaceTag } from "../format.mjs";
import { putTurn, markTurnsRewound, forgetTurnsCompletely, sha1, openStore } from "../store.mjs";
import { createPreStepHandler, dedupeDisplay } from "./injection.mjs";
import { createL0 } from "./l0.mjs";
import { createPipeline } from "./pipeline.mjs";
import { searchL1 } from "./knowledge.mjs";
import { renderCoreText } from "./core.mjs";
import { createUsageReader, registerPanelRoute } from "../panel.mjs";

const CONVERSATIONAL = new Set(["user", "agent-message"]);

function nChars(text) {
  return Array.from(text).length;
}

function renderToolItems(items, redact) {
  if (items.length === 0) return "no matching history";
  return items.map((item, index) => "[" + (index + 1) + "] " + (item.project ?? item.harness ?? "") + "\n" + maybeRedact(item.text, redact)).join("\n\n");
}

function renderToolKnowledge(items, redact) {
  if (items.length === 0) return "no matching knowledge";
  return items.map((item, index) => "[" + (index + 1) + "] " + maybeRedact(item.text, redact)).join("\n");
}

export async function startV2(ctx, config = {}) {
  const cfg = config;
  cfg.embedDir = cfg.embedDir || path.join(cfg.modelsDir, "hs-embed-1-onnx");
  cfg.rerankDir = cfg.rerankDir || path.join(cfg.modelsDir, "hs-rerank-1");
  const embedVer = path.basename(cfg.embedDir);
  const db = openStore(path.join(cfg.storageDir, "memory.db"), { warn: (message) => ctx.logger?.warn?.(message) });
  registerPanelRoute(ctx, { db, cfg, embedVer, usageReader: createUsageReader() });
  const warned = new Set();
  const warnOnce = (key, message) => {
    if (warned.has(key)) return;
    warned.add(key);
    ctx.logger?.warn?.(message);
  };
  const l0 = createL0({ db, cfg, logger: ctx.logger, warnOnce });
  const pipeline = createPipeline({ db, cfg, l0, llm: ctx.llm, logger: ctx.logger, warnOnce, embedVer });
  if (!cfg.distillProvider || !cfg.distillModel) {
    warnOnce("v2-route", "memory: distillProvider and distillModel are both required; background L1/core jobs will retry until configured");
  }

  // Core is stable: it is read on every prompt assembly, but never queried and
  // never reordered by the current message. A host without systemPrompt (tests)
  // still gets capture, tools and retrieval; core injection simply stays off.
  if (cfg.autoInject !== false && ctx.systemPrompt?.section) {
    ctx.systemPrompt.section({
      name: "memory:core",
      order: (ctx.systemPrompt.getSectionOrder?.("MCP_SERVERS") ?? 3100) + 1,
      text: (context) => {
        if (!cfg.injectSubagents && context?.agent?.session?.header?.origin === "subagent") return "";
        try {
          return renderCoreText(db, {
            maxItems: Number(cfg.coreMaxItems ?? 24),
            redact: (text) => maybeRedact(text, cfg.redact),
          });
        } catch (err) {
          ctx.logger?.warn?.("memory: core prompt unavailable: " + err.message);
          return "";
        }
      },
      interpolate: false,
    });
  }

  ctx.tools.register(defineTool({
    name: "memory_search",
    description: [
      "Search this machine's earlier harness history and the long-term knowledge store.",
      "Returns exact history passages and knowledge atoms; both are retrieved locally.",
      "Use it when the user refers to earlier work, decisions, files or incidents that are no longer in the current context.",
    ].join(" "),
    parameters: {
      query: { type: "string", required: true, description: "What to look for, phrased as a question or a description of the earlier work." },
      k: { type: "number", description: "How many passages and atoms to return. Defaults to 5, capped at 10." },
    },
    output: {
      schema: {
        type: "object",
        additionalProperties: false,
        properties: {
          items: {
            type: "array",
            required: true,
            items: { type: "object", additionalProperties: false, properties: { turn_id: { type: "number", required: true }, harness: { type: "string", required: true }, session_id: { type: "string", required: true }, ts: { type: "number" }, project: { type: "string" }, text: { type: "string", required: true }, truncated: { type: "boolean" }, score: { type: "number" } } },
          },
          knowledge: {
            type: "array",
            required: true,
            items: { type: "object", additionalProperties: false, properties: { id: { type: "string", required: true }, text: { type: "string", required: true }, type: { type: "string", required: true }, score: { type: "number" }, updated_at: { type: "number" } } },
          },
        },
      },
      render: (_args, value) => [{ type: "text", text: [renderToolItems(value.items, cfg.redact), renderToolKnowledge(value.knowledge, cfg.redact)].join("\n\n") }],
      presentationMeta: (_args, value) => ({ turns: value.items.map((item) => item.turn_id), knowledge: value.knowledge.map((item) => item.id) }),
    },
    async execute(args, exec = null) {
      const k = Math.min(10, Math.max(1, Number(args.k ?? 5)));
      const query = String(args.query);
      let queryVec = null;
      let knowledge = [];
      let items = [];
      try {
        const embedder = await l0.ensureEmbedder();
        const [embedded] = await embedder.embed([query]);
        queryVec = embedded.vec;
        const candidates = searchL1(db, { queryVec, embedVer, limit: Math.max(10, k * 3), coreMaxItems: 0 });
        if (candidates.length > 0) {
          const reranker = await l0.ensureReranker();
          knowledge = await rerankCandidates({
            query,
            candidates,
            render: (item) => item.text,
            rerank: async (pairs) => {
              const scores = await reranker.score(pairs);
              return pairs.map((_, index) => Number(scores[index]) || 0);
            },
            keep: k,
            compareTie: (left, right) => (right.score ?? 0) - (left.score ?? 0) || String(left.id).localeCompare(String(right.id)),
          });
        }
      } catch (err) {
        warnOnce("manual-knowledge", "memory: manual knowledge search unavailable: " + err.message);
      }
      try {
        // Explicit search is not subject to the automatic channel's
        // current-session exclusion; the caller asked for it by name.
        items = await l0.search(query, k, true, { queryVec });
      } catch (err) {
        warnOnce("manual-raw", "memory: raw recall unavailable: " + err.message);
      }
      const shown = dedupeDisplay([
        ...knowledge.map((item) => ({ ...item, layer: "l1", id: "knowledge:" + item.id, knowledgeId: item.id })),
        ...items.map((item) => ({ ...item, layer: "l0", id: "turn:" + item.turn_id })),
      ]);
      const shownKnowledge = shown.filter((item) => item.layer === "l1").slice(0, k);
      const shownItems = shown.filter((item) => item.layer === "l0").slice(0, k);
      return {
        items: shownItems.map((item) => {
          const out = { turn_id: item.turn_id, harness: item.harness, session_id: item.session_id, text: maybeRedact(item.text, cfg.redact), truncated: !!item.truncated };
          if (item.ts != null && Number.isFinite(Number(item.ts))) out.ts = Number(item.ts);
          if (item.project != null) out.project = String(item.project);
          if (Number.isFinite(Number(item.score))) out.score = Number(item.score);
          return out;
        }),
        knowledge: shownKnowledge.map((item) => {
          const out = { id: String(item.knowledgeId ?? item.id), text: maybeRedact(item.text, cfg.redact), type: String(item.kind ?? "fact") };
          const score = Number(item.rerankScore ?? item.score);
          if (Number.isFinite(score)) out.score = score;
          if (item.updatedAt != null && Number.isFinite(Number(item.updatedAt))) out.updated_at = Number(item.updatedAt);
          return out;
        }),
      };
    },
  }));

  ctx.tools.register(defineTool({
    name: "memory_forget",
    description: "Forget one history passage for good. Use only when the user explicitly asks to forget or delete a saved memory. This deletes the turn body, its chunk rows and every derived knowledge atom in one transaction; vector-file slots remain as holes and are not compacted yet.",
    parameters: {
      turn_id: { type: "number", required: true, description: "turn_id of the passage to forget (from memory_search)." },
    },
    output: {
      schema: { type: "object", additionalProperties: false, properties: { turn_id: { type: "number", required: true }, forgotten: { type: "boolean", required: true }, already_forgotten: { type: "boolean", required: true } } },
      render: (_args, value) => [{ type: "text", text: value.forgotten ? "forgotten turn " + value.turn_id : value.already_forgotten ? "turn " + value.turn_id + " was already forgotten" : "no such turn " + value.turn_id }],
    },
    async execute(args, exec = null) {
      const requested = Number(args.turn_id);
      if (!cfg.injectSubagents && exec?.agent?.session?.header?.origin === "subagent") {
        return { turn_id: Number.isInteger(requested) ? requested : 0, forgotten: false, already_forgotten: false };
      }
      const valid = Number.isInteger(requested) && requested > 0;
      const target = valid ? db.prepare("SELECT state FROM turn WHERE id = ?").get(requested) : null;
      if (!valid || !target) return { turn_id: valid ? requested : 0, forgotten: false, already_forgotten: false };
      if (target.state === "forgotten") {
        // A legacy soft-forget left the body behind; finish the hard delete even
        // though the tool reports the turn as already forgotten.
        forgetTurnsCompletely(db, [requested]);
        return { turn_id: requested, forgotten: false, already_forgotten: true };
      }
      const result = forgetTurnsCompletely(db, [requested]);
      return { turn_id: requested, forgotten: result.turns > 0, already_forgotten: false };
    },
  }));

  // Capture is identical to legacy: one row per completed conversational turn.
  // A failed putTurn is retried, never dropped: the state moves to a per-session
  // queue while the next turn becomes the current pending state.
  const sessionSeq = new Map();
  const pendingTurns = new Map();
  const retryTurns = new Map();
  const retryTimers = new Map();
  const nextSeq = (sessionId) => {
    if (!sessionSeq.has(sessionId)) {
      const row = db.prepare("SELECT COALESCE(MAX(seq), 0) AS m FROM turn WHERE harness = 'dsh' AND session_id = ?").get(sessionId);
      sessionSeq.set(sessionId, Number(row?.m ?? 0));
    }
    const seq = sessionSeq.get(sessionId) + 1;
    sessionSeq.set(sessionId, seq);
    return seq;
  };
  let disposed = false;
  const writeState = (session, sid, state) => {
    const userText = state.user.trim();
    const asstText = state.asst.join("\n\n").trim();
    const text = [userText, asstText].filter(Boolean).join("\n\n");
    if (!text) return true;
    let seq = null;
    try {
      seq = nextSeq(sid);
      const cwd = session.header?.cwd ?? session.cwd ?? null;
      putTurn(db, { harness: "dsh", session_id: sid, turn_key: state.key ?? "turn-" + seq, seq, project: workspaceTag(cwd), cwd, ts: state.ts ?? Date.now(), user_text: userText, asst_text: asstText, text, chars: nChars(text), hash: sha1(text) });
      return true;
    } catch (err) {
      if (seq != null) sessionSeq.set(sid, seq - 1);
      ctx.logger?.warn?.("memory capture failed: " + sid + "/" + (state.key ?? seq ?? "?" ) + ": " + err.message);
      return false;
    }
  };
  const scheduleRetry = (session, sid) => {
    if (disposed || retryTimers.has(sid)) return;
    const timer = setTimeout(() => {
      retryTimers.delete(sid);
      drainRetries(session, sid);
    }, 1000);
    timer.unref?.();
    retryTimers.set(sid, timer);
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
    if (disposed) return false;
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
    if (disposed || !event || typeof event.type !== "string") return;
    if (!cfg.captureSubagents && session.header?.origin === "subagent") return;
    const sid = String(session.id ?? "unknown");
    if (isRewindMarker(event)) {
      const keys = userMessagesInRange(session.log, event.surfaceOp.startSeq, event.surfaceOp.endSeq, CONVERSATIONAL);
      if (keys.length > 0) {
        try {
          markTurnsRewound(db, "dsh", sid, keys);
        } catch (err) {
          ctx.logger?.warn?.("memory rewind failed: " + sid + ": " + err.message);
        }
      }
      return;
    }
    if (event.type === "turn/end") {
      flush(session, sid);
      drainRetries(session, sid);
      pipeline.onTurnEnd("dsh", sid);
      return;
    }
    if (event.type === "user/message") {
      const message = event.data;
      if (!CONVERSATIONAL.has(message?.source?.kind)) return;
      const text = textOf(message).trim();
      if (!text) return;
      flush(session, sid);
      pendingTurns.set(sid, { key: message.id ?? null, user: text, asst: [], ts: event.time ?? null });
      return;
    }
    if (event.type === "assistant/message") {
      const state = pendingTurns.get(sid);
      if (!state) return;
      const text = textOf(event.data?.message);
      if (text) state.asst.push(text);
    }
  });

  const seedL1 = Number(cfg.injectSeedL1MaxItems ?? cfg.injectL1MaxItems ?? 8);
  const seedL0 = Number(cfg.injectSeedL0MaxItems ?? cfg.injectL0MaxItems ?? 8);
  if (cfg.autoInject && (seedL1 > 0 || seedL0 > 0 || Number(cfg.injectL1MaxItems ?? 8) > 0 || Number(cfg.injectL0MaxItems ?? 8) > 0)) {
    ctx.on("agent/pre-step", createPreStepHandler({
      name: "memory",
      cfg,
      logger: ctx.logger,
      warnOnce,
      db,
      embedVer,
      warm: l0.warm,
      ensureEmbedder: l0.ensureEmbedder,
      ensureReranker: l0.ensureReranker,
      searchL0: l0.search,
      redact: (text) => maybeRedact(text, cfg.redact),
    }), { prepend: true });
  }

  const timer = setInterval(() => { void l0.runIndexer(500, 64); }, 30_000);
  timer.unref?.();
  pipeline.start();
  const cleanup = async () => {
    if (disposed) return;
    disposed = true;
    clearInterval(timer);
    for (const retryTimer of retryTimers.values()) clearTimeout(retryTimer);
    retryTimers.clear();
    await pipeline.close();
    await l0.close();
    db.close();
  };
  ctx.effect(() => cleanup);
  void l0.warm().catch((err) => ctx.logger?.warn?.("memory warmup failed (" + cfg.embedDir + ", " + cfg.rerankDir + "): " + err.message));
}
