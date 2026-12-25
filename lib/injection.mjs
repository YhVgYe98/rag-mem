// Automatic per-turn injection: a durable startup block, plus recalled raw
// passages and reviewed knowledge atoms for the prompt. The source envelope
// records every served id so later turns and the manual tool can dedupe.
// Living outside index.js lets tests drive the whole channel with fake retrieval,
// embedding, reranking, review and startup selection.
import { createUserMessage } from "@deepseek-ai/dsh-llm";
import { rerankKnowledge, searchKnowledge as defaultSearchKnowledge } from "./knowledge.mjs";
import { isLowSignalQuery } from "./retrieval.mjs";
import { hiddenRanges, injectionState, lastAssistantTail } from "./session-state.mjs";
import { turnMetaByIds } from "./store.mjs";
import { isHuman, renderKnowledge, renderMemory, renderStartupKnowledge, textOf, workspaceTag } from "./format.mjs";

export function createPreStepHandler(deps) {
  const {
    name,
    cfg,
    logger = null,
    warnOnce = () => {},
    db,
    embedVer,
    warm,
    ensureEmbedder,
    ensureReranker,
    search,
    searchKnowledge = defaultSearchKnowledge,
    reviewKnowledge = async () => { throw new Error("knowledge reviewer unavailable"); },
    startupKnowledge = async () => [],
    recordKnowledgeLikes = () => {},
  } = deps;

  // A completed review with no output (every candidate rejected, or every
  // approved atom dropped by the budget) cannot write knowledgeAt into the log.
  // Remember that cycle in-process so it is not re-run every turn; after a
  // restart the visible log remains the durable source.
  const knowledgeCycles = new Map();

  return async ({ agent, messages, step, signal, modelSelection }, next) => {
    const decision = await next();
    if (decision.kind === "reject" || signal.aborted) return decision;
    try {
      if (!cfg.injectSubagents && agent.session.header?.origin === "subagent") return decision;
      const human = [...decision.messages].reverse().find(isHuman);
      const prompt = textOf(human).trim();
      if (!prompt) return decision;
      const sid = String(agent.session.id ?? "unknown");
      if (step !== 1) return decision;
      // "继续" / "ok" carry no retrieval intent: recalling for them returns the
      // prompt itself or unrelated neighbours, so automatic recall sits this
      // turn out. The tool still works when the model wants history explicitly.
      if (isLowSignalQuery(prompt)) return decision;

      const log = agent.session?.log;
      if (!Array.isArray(log)) {
        warnOnce("session-log", "memory: session.log unavailable; continuing in per-turn mode without dedupe");
      }
      const ranges = Array.isArray(log) ? hiddenRanges(log) : [];
      const state = Array.isArray(log)
        ? injectionState(log, { ranges, kind: name })
        : { seeded: true, ids: new Set(), knowledgeIds: new Set(), humanTurns: 0, knowledgeAt: null, rawAt: null, knowledgePending: false, knowledgePendingSource: null, startupPending: false };
      const seeded = state.seeded;
      const seen = state.ids;
      const seenKnowledge = state.knowledgeIds;
      const seenIds = [...seen].filter((id) => Number.isInteger(id));
      const turnIndex = Math.max(0, Number(state.humanTurns) || 0) + 1;
      const memoryCycle = knowledgeCycles.get(sid) ?? {};
      const recordedAt = state.knowledgeAt == null
        ? -1
        : (Number.isInteger(Number(state.knowledgeAt)) ? Number(state.knowledgeAt) : -1);
      const rememberedAt = Number.isInteger(Number(memoryCycle.knowledgeAt)) ? Number(memoryCycle.knowledgeAt) : -1;
      const knowledgeAt = Math.max(recordedAt, rememberedAt);
      const pending = memoryCycle.pending !== undefined
        ? memoryCycle.pending === true
        : state.knowledgePending === true;
      const pendingSource = memoryCycle.pendingSource !== undefined
        ? memoryCycle.pendingSource
        : state.knowledgePendingSource ?? null;
      const retrySource = pending
        ? pendingSource ?? (knowledgeAt < 0 ? "seed" : "auto")
        : null;

      const cycleEnabled = cfg.cycleEnabled !== false;
      const cycleKnowledgeEnabled = cfg.cycleKnowledgeEnabled !== false;
      const rawAt = Number.isInteger(Number(state.rawAt)) ? Number(state.rawAt) : -1;
      const rawEvery = Math.max(1, Math.round(Number(cfg.perTurnEveryTurns) || 1));
      // The seed raw channel is one-time and must survive cycle.enabled=false;
      // only the recurring raw channel is gated by it.
      const rawDue = !seeded || (cycleEnabled && (rawAt < 0 || turnIndex - rawAt >= rawEvery));
      const k = Math.max(0, Math.round(Number(seeded ? (rawDue ? cfg.perTurnK : 0) : cfg.seedK) || 0));
      const startupLimit = cfg.knowledgeAutoInject
        ? (!seeded || state.startupPending === true ? Math.max(0, Math.round(Number(cfg.startBlockK) || 0)) : 0)
        : 0;
      const every = Math.max(1, Math.round(Number(cfg.knowledgeEveryTurns) || 2));
      const retrySeedKnowledge = seeded && retrySource === "seed";
      const retryAutoKnowledge = seeded && retrySource === "auto";
      const dueKnowledge = cycleEnabled && cycleKnowledgeEnabled && seeded && !pending
        && (knowledgeAt < 0 || turnIndex - knowledgeAt >= every);
      const knowledgeCap = !seeded || retrySeedKnowledge ? cfg.knowledgeSeedK : cfg.knowledgeK;
      const knowledgeLimit = cfg.knowledgeAutoInject ? Math.max(0, Math.round(Number(knowledgeCap) || 0)) : 0;
      const wantsKnowledge = knowledgeLimit > 0
        && (!seeded || retrySeedKnowledge
          || (cycleEnabled && cycleKnowledgeEnabled && (retryAutoKnowledge || dueKnowledge)));
      const knowledgeSource = !seeded || retrySeedKnowledge ? "seed" : "auto";
      const needsRecall = k > 0 || wantsKnowledge;
      if (k <= 0 && !wantsKnowledge && startupLimit <= 0) return decision;

      let ready = false;
      if (needsRecall) {
        // A 3 s race bounds the wait, but racing and then awaiting the same
        // promise again would still block. When warmup misses the deadline this
        // turn is skipped; the next one finds it ready.
        let timer;
        const timeout = new Promise((resolve) => { timer = setTimeout(() => resolve(false), 3000); });
        ready = await Promise.race([warm().then(() => true, () => false), timeout]);
        clearTimeout(timer);
      }
      // Do not emit a startup-only block when the seed channels still need the
      // engine. Such a block would mark the session seeded and permanently skip
      // seedK/knowledgeSeedK (the live profile has perTurnK=0, making the loss
      // invisible until no raw recall appears at all). A warm miss simply retries
      // the whole seed next turn.
      if (!ready && needsRecall) return decision;

      // The startup block is a DB-only, usefulness-ranked view (MEMORY.md-like);
      // it is not reviewed, not scored against this prompt, and not charged to
      // injectMaxChars. It is injected once when the session is first seeded (and
      // retried if its first DB read failed).
      let startup = [];
      let startupFailed = false;
      if (startupLimit > 0) {
        try {
          const scope = workspaceTag(agent.session?.header?.cwd ?? agent.session?.cwd) || "global";
          startup = await startupKnowledge({ scopes: [...new Set([scope, "global"])], limit: startupLimit });
        } catch (err) {
          startupFailed = true;
          warnOnce("startup", "memory: startup knowledge unavailable: " + err.message);
        }
      }
      if (!ready && startup.length === 0) return decision;

      const startupIds = new Set(startup.map((it) => it.id));
      const anchor = (() => {
        if (!cfg.anchorQuery) return prompt;
        if ([...prompt].length >= cfg.anchorBelowChars) return prompt;
        const tail = lastAssistantTail(log, cfg.anchorMaxChars, ranges);
        return tail ? tail + "\n" + prompt : prompt;
      })();

      // One query embedding feeds knowledge search; raw search does its own
      // embedding when it needs one. Both are local model calls, not tokens.
      let queryVec = null;
      let knowledgeFailed = false;
      if (wantsKnowledge && ready) {
        try {
          const embedder = await ensureEmbedder();
          const [embedded] = await embedder.embed([anchor]);
          queryVec = embedded.vec;
        } catch (err) {
          knowledgeFailed = true;
          warnOnce("knowledge-embed", "memory: knowledge retrieval unavailable: " + err.message);
        }
      }

      // Cross-turn text dedupe: a re-asked question can pull the same fork copy
      // into two consecutive turns even though the turn ids differ. This is an
      // optimization only; a DB read failure must not take the whole injection
      // (including the startup block/raw recall) down with it.
      let seenTexts = [];
      try {
        seenTexts = [...turnMetaByIds(db, seenIds.slice(0, 30)).values()].map((meta) => meta.text);
      } catch (err) {
        warnOnce("seen-texts", "memory: dedupe metadata unavailable: " + err.message);
      }
      let items = [];
      if (k > 0 && ready) {
        try {
          items = await search(anchor, k, true, {
            excludeSessionId: sid,
            skipTurnIds: new Set(seenIds),
            avoidTexts: seenTexts,
            echoQuery: prompt,
            queryVec,
          });
        } catch (err) {
          warnOnce("raw-search", "memory: raw recall unavailable: " + err.message);
        }
      }
      // Weak raw matches are worse than nothing: they cost prompt budget and read
      // as authoritative. The gate is per passage, so a seed can still inject two.
      const kept = cfg.minScore > 0 ? items.filter((it) => (it.score ?? 0) >= cfg.minScore) : items;

      const knowledgeScope = workspaceTag(agent.session?.header?.cwd ?? agent.session?.cwd) || "global";
      const knowledgeScopes = [...new Set([knowledgeScope, "global"])];
      let knowledge = [];
      let reviewFailed = false;
      if (wantsKnowledge && queryVec) {
        const candidateLimit = Math.min(50, Math.max(10, knowledgeLimit * 3));
        // A DB error here must not take raw recall down with it; the whole
        // knowledge branch is optional, just like the reviewer it feeds.
        let candidates = [];
        try {
          candidates = searchKnowledge(db, {
            queryVec,
            scopes: knowledgeScopes,
            embedVer,
            k: candidateLimit,
          }).filter((it) => {
            const minScore = Number(cfg.knowledgeMinScore) || 0;
            return (minScore <= 0 || (it.score ?? 0) >= minScore)
              && !seenKnowledge.has(it.id)
              && !startupIds.has(it.id);
          });
        } catch (err) {
          reviewFailed = true;
          warnOnce("knowledge-search", "memory: knowledge retrieval failed; retrying next turn: " + err.message);
        }
        if (!reviewFailed && candidates.length > 0) {
          try {
            const ranked = await rerankKnowledge({
              query: anchor,
              items: candidates,
              limit: candidateLimit,
              enabled: cfg.knowledgeRerank,
              rerank: async (pairs) => {
                const reranker = await ensureReranker();
                const scores = await reranker.score(pairs);
                return pairs.map((_, index) => Number(scores[index]) || 0);
              },
              logger,
            });
            knowledge = await reviewKnowledge({
              agent,
              query: anchor,
              candidates: ranked,
              source: knowledgeSource,
              contextLog: log,
              modelSelection,
              signal,
            });
            if (!Array.isArray(knowledge)) throw new Error("reviewer returned no list");
            knowledge = knowledge.slice(0, knowledgeLimit);
          } catch (err) {
            reviewFailed = true;
            warnOnce("knowledge-review", "memory: knowledge review failed; retrying next turn: " + err.message);
            knowledge = [];
          }
        }
      } else if (wantsKnowledge && knowledgeFailed) {
        reviewFailed = true;
      }
      if (signal.aborted) return decision;

      // Persist this cycle's outcome even when no message can carry the envelope:
      // a rejected/empty review still must suppress the next turn's same search.
      if (wantsKnowledge && !knowledgeFailed && queryVec && !reviewFailed) {
        knowledgeCycles.set(sid, { knowledgeAt: turnIndex, pending: false, pendingSource: null });
      } else if (wantsKnowledge && (reviewFailed || knowledgeFailed)) {
        knowledgeCycles.set(sid, { ...memoryCycle, pending: true, pendingSource: knowledgeSource });
      }

      if (kept.length === 0 && knowledge.length === 0 && startup.length === 0) return decision;

      // Total budget for recalled passages and reviewed atoms. The startup block
      // is intentionally outside this budget: it has its own atom-count cap.
      const keptTurns = [...kept];
      const keptKnowledge = [...knowledge];
      const blockLength = () => {
        const turnText = keptTurns.length > 0 ? renderMemory(keptTurns, cfg.redact) : "";
        const knowText = keptKnowledge.length > 0 ? renderKnowledge(keptKnowledge, cfg.redact) : "";
        return turnText.length + knowText.length + (turnText.length > 0 && knowText.length > 0 ? 2 : 0);
      };
      while (keptTurns.length > 0 && blockLength() > cfg.injectMaxChars) keptTurns.pop();
      while (keptKnowledge.length > 0 && blockLength() > cfg.injectMaxChars) keptKnowledge.pop();
      if (keptTurns.length === 0 && keptKnowledge.length === 0 && startup.length === 0) return decision;
      // Likes belong to atoms that actually make it into the prompt, not to
      // every candidate the reviewer happened to approve.
      if (keptKnowledge.length > 0) {
        try {
          recordKnowledgeLikes(keptKnowledge, { source: knowledgeSource, sessionId: sid });
        } catch (err) {
          warnOnce("knowledge-like", "memory: knowledge like persistence failed: " + err.message);
        }
      }

      const startupText = startup.length > 0 ? renderStartupKnowledge(startup, cfg.redact) : "";
      const turnText = keptTurns.length > 0 ? renderMemory(keptTurns, cfg.redact) : "";
      const knowText = keptKnowledge.length > 0 ? renderKnowledge(keptKnowledge, cfg.redact) : "";
      const text = [startupText, turnText, knowText].filter(Boolean).join("\n\n");
      const source = { kind: name, form: "recall", version: 1, turns: keptTurns.map((it) => it.turn_id), turnIndex };
      if (keptTurns.length > 0) source.rawAt = turnIndex;
      if (startup.length > 0) source.startBlock = startup.map((it) => it.id);
      if (startupFailed) source.startupPending = true;
      if (keptKnowledge.length > 0) {
        source.knowledge = keptKnowledge.map((it) => it.id);
        source.knowledgeAt = turnIndex;
      } else if (wantsKnowledge && !reviewFailed && !knowledgeFailed && queryVec) {
        // A completed review with zero approved atoms still consumes the cycle;
        // otherwise every turn would re-run the same failed search.
        source.knowledgeAt = turnIndex;
      }
      if (reviewFailed || knowledgeFailed) {
        source.knowledgePending = true;
        source.knowledgePendingSource = knowledgeSource;
      }
      return { ...decision, messages: [...decision.messages, createUserMessage({ content: [{ type: "text", text }], source })] };
    } catch (err) {
      logger?.warn?.("memory injection skipped: " + err.message);
      return decision;
    }
  };
}
