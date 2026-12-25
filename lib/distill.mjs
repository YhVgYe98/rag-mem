// Knowledge distillation: turn a short window of recent conversation into a
// few atoms (<=distillMaxChars, default 160), then reconcile them against the nearest existing atoms
// in a *fresh* model context (ADD / UPDATE / DELETE / NOOP).
//
// Two design rules shape this module:
// 1. Nothing here touches the main conversation context. The caller passes a
//    window of captured turns and an injected LLM callback; prompts and answers
//    stay in the plugin's own SQLite (knowledge/knowledge_audit).
// 2. The generation and the reconciliation are separate calls, because the
//    reconciliation needs the candidates before it can retrieve neighbours.
import {
  cleanKnowledgeText,
  fitKnowledgeContext,
  knowledgeCharCount,
  knowledgeEmbeddingText,
  knowledgeHash,
  normalizeKnowledgeText,
  findKnowledgeByHash,
  getKnowledge,
  insertKnowledge,
  updateKnowledge,
  deleteKnowledge,
  searchKnowledge,
  recordKnowledgeAudit,
} from "./knowledge.mjs";
import { countTurnsAfter, earliestTurnsAfter, getDistillCursor } from "./store.mjs";

/**
 * Pure trigger/planning step: should this session distill now, and over which
 * window, scope and model route? Extracted from the plugin entry point so the
 * trigger math is testable without dsh, an LLM or model files.
 *
 * Returns null when there is nothing to do; {skipped:"no-route"} when the
 * window exists but no route can be resolved; otherwise the run plan.
 */
export function planDistillRun({ db, config = {}, session = null, sessionId, scopeFallback = "global" } = {}) {
  const everyTurns = Math.max(1, Math.round(Number(config.distillEveryTurns) || 5));
  const windowTurns = Math.max(everyTurns, Math.round(Number(config.distillWindowTurns) || 5));
  const cursor = getDistillCursor(db, sessionId);
  if (countTurnsAfter(db, { sessionId, afterSeq: cursor }) < everyTurns) return null;
  // Oldest-first: a newest-first window skipped past earlier evidence, and the
  // cursor then jumped over turns that were never distilled.
  const turns = earliestTurnsAfter(db, { sessionId, afterSeq: cursor, limit: windowTurns });
  if (turns.length === 0) return null;
  const configured = config.distillProvider && config.distillModel;
  let route = null;
  if (configured) {
    route = { provider: String(config.distillProvider), model: String(config.distillModel) };
    if (config.distillReasoningEffort) route.reasoningEffort = String(config.distillReasoningEffort);
  } else {
    const logged = resolveRouteFromLog(session?.log);
    // Keep only provider/model from the session route: the conversation's own
    // reasoning effort must not make this auxiliary call expensive. Distillation
    // effort is opt-in through distillReasoningEffort.
    if (logged) route = { provider: logged.provider, model: logged.model };
  }
  if (!route) return { skipped: "no-route", cursor, pending: turns.length };
  // Atoms belong to the current workspace (the next session that needs them
  // retrieves there); the turn's project is only the fallback for callers
  // without a workspace, and "global" the last resort for very old rows.
  const scope = scopeFallback || turns[turns.length - 1].project || "global";
  const windowCfg = { ...DEFAULT_DISTILL_CONFIG, ...config };
  return {
    cursor,
    turns,
    route,
    scope,
    // Kept for logging/compat only: the cursor follows the covered window, not
    // the last turn a newer-first read happened to see.
    lastSeq: Number(turns[turns.length - 1].seq),
    budgetWarning: windowBudgetWarning({
      everyTurns,
      maxCharsPerTurn: windowCfg.windowMaxCharsPerTurn,
      maxTotalChars: windowCfg.windowMaxTotalChars,
    }),
  };
}

export const DEFAULT_DISTILL_CONFIG = {
  maxChars: 160,
  maxFacts: 3,
  neighbors: 5,
  retries: 2,
  embedVer: "",
  model: null,
  extractMaxTokens: 700,
  decideMaxTokens: 800,
  // 0 means no cap: the default window is five complete turns, not a
  // character-budgeted sample of them. Positive values remain available to
  // callers that deliberately trade evidence for a tighter prompt.
  windowMaxCharsPerTurn: 0,
  windowMaxTotalChars: 0,
  minWindowChars: 80,
};

/** Latest model route recorded in the session log (request/header snapshots). */
export function resolveRouteFromLog(log) {
  if (!Array.isArray(log)) return null;
  for (let index = log.length - 1; index >= 0; index -= 1) {
    const event = log[index];
    if (event?.type !== "request/header") continue;
    const config = event.data?.header?.config;
    if (!config || typeof config.provider !== "string" || !config.provider) continue;
    if (typeof config.model !== "string" || !config.model) continue;
    const route = { provider: config.provider, model: config.model };
    if (typeof config.reasoningEffort === "string" && config.reasoningEffort) route.reasoningEffort = config.reasoningEffort;
    return route;
  }
  return null;
}

/**
 * Render the evidence window oldest-first. maxCharsPerTurn and maxTotalChars
 * are optional safety caps; 0 (the default) keeps each turn's full text and the
 * whole window. The cursor has to move with the evidence the prompt actually
 * saw, so the result carries the included turns (for source_turns) and the seq
 * of the last turn the window covered. Empty turns carry no text but still
 * advance it, otherwise a quiet stretch would be re-read on every run. A tight
 * budget drops the newest turns instead, and the first non-empty turn is always
 * included so the cursor cannot stall.
 */
export function buildWindow(turns, options = {}) {
  const maxCharsPerTurn = Number(options.maxCharsPerTurn ?? 0);
  const maxTotalChars = Number(options.maxTotalChars ?? 0);
  if (!Array.isArray(turns) || turns.length === 0) return { text: "", includedTurns: [], coveredSeq: null };
  const chunks = [];
  const includedTurns = [];
  let used = 0;
  let coveredSeq = null;
  for (const turn of turns) {
    const user = String(turn?.user_text ?? "").trim();
    const assistant = String(turn?.asst_text ?? "").trim();
    const body = [user ? "用户: " + user : "", assistant ? "助手: " + assistant : ""].filter(Boolean).join("\n");
    const seq = Number(turn?.seq);
    if (!body) {
      // Nothing to distill, but the turn is covered: no character cost.
      if (Number.isInteger(seq)) coveredSeq = seq;
      continue;
    }
    let clipped = body;
    if (maxCharsPerTurn > 0 && Array.from(clipped).length > maxCharsPerTurn) clipped = Array.from(clipped).slice(0, maxCharsPerTurn).join("") + "…";
    const cost = Array.from(clipped).length + (chunks.length > 0 ? 2 : 0);
    if (maxTotalChars > 0 && chunks.length > 0 && used + cost > maxTotalChars) break;
    chunks.push(clipped);
    includedTurns.push(turn);
    used += cost;
    if (Number.isInteger(seq)) coveredSeq = seq;
  }
  return { text: chunks.join("\n\n"), includedTurns, coveredSeq };
}

/** Text-only wrapper kept for callers that do not need the cursor bookkeeping. */
export function buildWindowText(turns, options = {}) {
  return buildWindow(turns, options).text;
}

/**
 * Cursor to persist after one run: a successful run and the terminal skips
 * (no-facts/window-too-small/max-tokens) consumed the evidence and must advance,
 * while a transient failure (llm-error/embedder-unavailable) has to leave the
 * window in place so the next turn retries it. Runs without a covered seq never
 * move.
 */
export function distillCursorTarget(result) {
  if (!result || !Number.isInteger(result.coveredSeq)) return null;
  if (!result.skipped || result.skipped === "no-facts" || result.skipped === "window-too-small" || result.skipped === "max-tokens") return result.coveredSeq;
  return null;
}

/**
 * Report a positive per-turn/total cap that cannot fit one run's worth of
 * full-size turns: a run is triggered every everyTurns turns, so a smaller
 * budget covers fewer turns than the trigger and the cursor falls behind.
 * 0 means no cap, so the default full-text window never warns. Reported, never
 * auto-corrected: a cheaper run with a lagging cursor may be the operator's
 * choice.
 */
export function windowBudgetWarning({ everyTurns, maxCharsPerTurn, maxTotalChars }) {
  const turns = Math.max(1, Math.round(Number(everyTurns) || 1));
  const perTurn = Number(maxCharsPerTurn);
  const budget = Number(maxTotalChars);
  if (!(perTurn > 0) || !(budget > 0)) return null;
  const needed = turns * (perTurn + 2);
  if (budget >= needed) return null;
  return "distillation window budget " + String(maxTotalChars) + " chars cannot fit " + turns + " full " + perTurn + "-char turns (" + needed + " needed); each run will cover fewer turns than the trigger and the cursor will lag";
}

const TYPE_LINE = "preference | fact | decision | procedure | lesson";

export function extractSystemPrompt({ maxChars, maxFacts }) {
  return [
    "你是 dsh 的长期记忆抽取器。只输出 JSON，不输出解释或 Markdown 代码块。",
    "从给定的最近对话中抽取值得长期保留的原子知识。",
    "规则：",
    "1. 每条知识只表达一个事实，用不超过 " + maxChars + " 个字符（含空白），越短越好。",
    "2. 自包含：不出现“这个/那个/他/上面/刚才/之前”等指代；需要时补全主语和上下文（项目、文件、命令）。",
    "3. 只抽取这些类型：preference（用户偏好/习惯/约束）、fact（项目/环境/文件/版本的客观事实）、decision（已做的决定及理由）、procedure（可复用的命令/流程/步骤）、lesson（踩坑与教训：什么会失败、为什么、改用 X）。",
    "4. 忽略：寒暄、临时状态、工具原始输出、代码或文档里能直接查到的事实、密钥与隐私信息。",
    "5. assistant 的推测不记；只记明确的结论、决定或可验证的事实。",
    "6. 不编造；证据不足就不输出。最多 " + maxFacts + " 条；没有可记的就返回空数组。语言跟随对话主要语言。",
    "7. context 是可选的适用范围：只有当对话明确说明这条知识适用于什么对象、条件或场景时才填写一句很短的话；正文 + context 合计不超过 " + maxChars + " 字。没有就省略或空字符串。不要为了填字段而编造，也不要强制写项目/板卡/版本等具体信息。",
    '输出格式：{"facts":[{"text":"...","type":"' + TYPE_LINE + '","importance":1,"context":"可选，适用范围"}]}',
  ].join("\n");
}

export function decideSystemPrompt({ maxChars }) {
  return [
    "你是 dsh 的记忆整理器。只输出 JSON，不输出解释或 Markdown 代码块。",
    "给定新抽取的知识候选（candidates），以及每条候选最相近的已有知识（neighbors），为每条候选选择且只选择一个操作：",
    "ADD：新增一条知识（text 必填；正文 + context 合计不超过 " + maxChars + " 字；context 可选，表示适用范围）。",
    "UPDATE：改写某条已有知识（target_id 必填，text 必填）；新文本必须覆盖旧文本的信息，正文 + context 合计不超过 " + maxChars + " 字。context 省略则保留原值，显式给出则替换。",
    "DELETE：删除某条已有知识（target_id 必填）；仅当它明显错误、是噪声、或与候选冲突且应被移除；必须给出 reason。",
    "NOOP：已有知识已经完整覆盖该信息，或候选无关紧要。",
    "规则：",
    "1. target_id 只能从该候选的 neighbors 里选；每条候选只出一个决策；同一 target_id 整批最多被一个决策使用（按候选顺序先到先得）。",
    "2. 同一事实不要同时 ADD 和 DELETE；取代旧知识请用 UPDATE。",
    "3. 不确定时选 NOOP；不要为了“整理”而改写。",
    '输出格式：{"decisions":[{"candidate":0,"op":"ADD","text":"...","context":"可选"},{"candidate":1,"op":"UPDATE","target_id":"k_...","text":"...","context":"可选","reason":"..."}]}',
  ].join("\n");
}

export function buildExtractionPrompt({ windowText, maxChars, maxFacts, feedback = "" }) {
  const lines = [
    "最近对话（时间顺序）：",
    windowText,
    "",
    "请抽取最多 " + maxFacts + " 条长期知识，正文 + context 每条合计不超过 " + maxChars + " 字，输出 JSON。",
  ];
  if (feedback) lines.push("", "上次输出不合格：" + feedback, "请重新输出完整 JSON。");
  return lines.join("\n");
}

export function buildDecisionPrompt({ candidates, maxChars, feedback = "" }) {
  const payload = candidates.map((candidate) => ({
    candidate: candidate.index,
    text: candidate.text,
    type: candidate.type,
    context: candidate.context ?? null,
    neighbors: candidate.neighbors.map((neighbor) => ({ id: neighbor.id, text: neighbor.text, type: neighbor.type, context: neighbor.context ?? null, created_at: neighbor.createdAt })),
  }));
  const lines = [
    "新抽取的知识候选，以及每条候选最相近的已有知识：",
    JSON.stringify(payload, null, 2),
    "",
    "请为每条 candidate 选择且只选择一个操作（ADD/UPDATE/DELETE/NOOP），输出 JSON。",
    "UPDATE/DELETE 的 target_id 必须来自该 candidate 的 neighbors；UPDATE 后的正文 + context 合计不超过 " + maxChars + " 字。",
  ];
  if (feedback) lines.push("", "上次输出不合格：" + feedback, "请重新输出完整 JSON。");
  return lines.join("\n");
}

const FENCE = String.fromCharCode(96) + String.fromCharCode(96) + String.fromCharCode(96);

function stripFence(text) {
  let value = String(text).trim();
  if (value.startsWith(FENCE)) {
    const endOfFirstLine = value.indexOf("\n");
    if (endOfFirstLine >= 0) value = value.slice(endOfFirstLine + 1);
    if (value.endsWith(FENCE)) value = value.slice(0, -FENCE.length);
    value = value.trim();
  }
  return value;
}

/** Parse a JSON object even when the model wrapped it in prose or a code fence. */
export function parseJsonObject(text) {
  if (typeof text !== "string" || text.trim() === "") return null;
  const value = stripFence(text);
  try {
    return JSON.parse(value);
  } catch {}
  const start = value.indexOf("{");
  const end = value.lastIndexOf("}");
  if (start >= 0 && end > start) {
    try {
      return JSON.parse(value.slice(start, end + 1));
    } catch {}
  }
  return null;
}

/** Validate one extracted fact; too-long facts are reported so the caller regenerates. */
export function normalizeFact(raw, maxChars) {
  if (!raw || typeof raw !== "object") return { ok: false, reason: "not_object" };
  const text = cleanKnowledgeText(raw.text ?? raw.memory ?? "");
  if (!text) return { ok: false, reason: "empty" };
  const totalChars = Array.from(text).length;
  if (totalChars > maxChars) return { ok: false, reason: "too_long", text, chars: totalChars };
  const chars = knowledgeCharCount(text);
  if (chars < 4) return { ok: false, reason: "too_short", text, chars };
  const type = String(raw.type ?? "fact").toLowerCase();
  const importance = Number.isFinite(Number(raw.importance)) ? Math.min(3, Math.max(1, Math.round(Number(raw.importance)))) : 2;
  const context = fitKnowledgeContext(text, raw.context ?? "", maxChars);
  return { ok: true, fact: { text, type, importance, chars, context: context || null } };
}

export function parseFactsResponse(text, { maxChars, maxFacts }) {
  const payload = parseJsonObject(text);
  if (!payload) return { facts: [], rejected: [], error: "无法解析 JSON" };
  const list = Array.isArray(payload) ? payload : Array.isArray(payload.facts) ? payload.facts : null;
  if (!list) return { facts: [], rejected: [], error: "JSON 缺少 facts 数组" };
  const facts = [];
  const rejected = [];
  for (const raw of list) {
    const normalized = normalizeFact(raw, maxChars);
    if (normalized.ok) facts.push(normalized.fact);
    else rejected.push(normalized);
  }
  const capped = facts.slice(0, Math.max(1, Number(maxFacts) || 3));
  if (facts.length > capped.length) rejected.push({ reason: "too_many", count: facts.length });
  return { facts: capped, rejected, error: null };
}

function factFeedback(parsed) {
  const parts = [];
  if (parsed.error) parts.push(parsed.error);
  const tooLong = parsed.rejected.filter((item) => item.reason === "too_long");
  if (tooLong.length > 0) {
    parts.push("以下知识超长：" + tooLong.map((item) => '"' + String(item.text ?? "").slice(0, 40) + '"(' + item.chars + "字)").join("；") + "，请压缩到限制以内");
  }
  const other = parsed.rejected.filter((item) => item.reason !== "too_long");
  if (other.length > 0) parts.push("以下条目无效（" + other.map((item) => item.reason).slice(0, 5).join("、") + "），请修正");
  return parts.join("；") || "输出不符合格式要求";
}

function validateDecision(raw, candidate, maxChars) {
  const op = String(raw?.op ?? "").toUpperCase();
  const ids = new Set(candidate.neighbors.map((neighbor) => neighbor.id));
  if (op === "ADD") {
    const text = cleanKnowledgeText(raw?.text ?? candidate.text);
    if (!text) return { error: "ADD 缺少 text" };
    const chars = Array.from(text).length;
    if (chars > maxChars) return { error: "ADD 文本超长（" + chars + "字）" };
    const decision = { op: "ADD", text };
    // Same contract as UPDATE: an omitted context inherits the candidate body,
    // an explicit value replaces it (even when it is null).
    if (Object.prototype.hasOwnProperty.call(raw ?? {}, "context")) decision.context = fitKnowledgeContext(text, raw.context ?? "", maxChars) || null;
    return decision;
  }
  if (op === "UPDATE") {
    const targetId = String(raw?.target_id ?? "");
    if (!ids.has(targetId)) return { error: "UPDATE 的 target_id 不在 neighbors 中" };
    const text = cleanKnowledgeText(raw?.text ?? "");
    if (!text) return { error: "UPDATE 缺少 text" };
    const chars = Array.from(text).length;
    if (chars > maxChars) return { error: "UPDATE 文本超长（" + chars + "字）" };
    const decision = { op: "UPDATE", targetId, text };
    if (Object.prototype.hasOwnProperty.call(raw ?? {}, "context")) decision.context = fitKnowledgeContext(text, raw.context ?? "", maxChars) || null;
    return decision;
  }
  if (op === "DELETE") {
    const targetId = String(raw?.target_id ?? "");
    if (!ids.has(targetId)) return { error: "DELETE 的 target_id 不在 neighbors 中" };
    const reason = raw?.reason == null ? null : String(raw.reason).slice(0, 200);
    return { op: "DELETE", targetId, reason };
  }
  if (op === "NOOP") return { op: "NOOP" };
  return { error: "未知操作：" + (op || "(空)") };
}

/**
 * Keep at most one UPDATE/DELETE per target atom. Two candidates of one batch
 * may pick the same neighbour, and decision retries merge decision maps across
 * attempts, so the check has to run on the final map rather than on one
 * response. Deterministic rule: the lowest candidate index owns the target;
 * later decisions are reported and fall back to "no valid decision" (NOOP with
 * neighbours, ADD without), so no row is rewritten twice or deleted right after
 * being rewritten.
 */
function firstDecisionPerTarget(decisions) {
  const kept = new Map();
  const owners = new Map();
  const duplicates = [];
  const indexes = [...decisions.keys()].sort((left, right) => left - right);
  for (const index of indexes) {
    const decision = decisions.get(index);
    if (decision.op !== "UPDATE" && decision.op !== "DELETE") {
      kept.set(index, decision);
      continue;
    }
    const owner = owners.get(decision.targetId);
    if (owner !== undefined) {
      duplicates.push({ index, owner, targetId: decision.targetId });
      continue;
    }
    owners.set(decision.targetId, index);
    kept.set(index, decision);
  }
  return { decisions: kept, duplicates };
}

/**
 * Turn candidates plus their final decisions into storage operations. Exact
 * duplicates are NOOP; a candidate without neighbours can only be ADD (there is
 * no target to UPDATE/DELETE and a model NOOP must not drop it); a candidate
 * with neighbours but no valid decision is NOOP.
 */
export function buildKnowledgeOps(candidates, decisions) {
  const ops = [];
  for (const candidate of candidates) {
    if (candidate.existing) {
      ops.push({ kind: "NOOP", candidate, reason: "exact-duplicate" });
      continue;
    }
    if (candidate.neighbors.length === 0) {
      ops.push({ kind: "ADD", candidate });
      continue;
    }
    const decision = decisions.get(candidate.index);
    if (decision) ops.push({ kind: decision.op, candidate, decision });
    else ops.push({ kind: "NOOP", candidate, reason: "no-valid-decision" });
  }
  return ops;
}

/** Final body of an ADD: an explicit decision wins, the candidate is the fallback. */
function addAtomBody({ candidate, decision = null }) {
  const text = decision ? decision.text : candidate.text;
  const context = decision && Object.prototype.hasOwnProperty.call(decision, "context") ? decision.context : candidate.context ?? null;
  return { text, context };
}

export function parseDecisionsResponse(text, { candidates, maxChars }) {
  const payload = parseJsonObject(text);
  if (!payload) return { decisions: null, errors: ["无法解析 JSON"], duplicates: [] };
  const list = Array.isArray(payload.decisions) ? payload.decisions : null;
  if (!list) return { decisions: null, errors: ["JSON 缺少 decisions 数组"], duplicates: [] };
  const byIndex = new Map();
  const errors = [];
  const seen = new Set();
  for (const raw of list) {
    const index = Number(raw?.candidate);
    if (!Number.isInteger(index)) {
      errors.push("candidate 索引不是整数");
      continue;
    }
    const candidate = candidates.find((item) => item.index === index);
    if (!candidate) {
      errors.push("candidate " + index + " 不存在");
      continue;
    }
    if (seen.has(index)) {
      errors.push("candidate " + index + " 重复");
      continue;
    }
    seen.add(index);
    const decision = validateDecision(raw, candidate, maxChars);
    if (decision.error) errors.push("candidate " + index + ": " + decision.error);
    else byIndex.set(index, decision);
  }
  const unique = firstDecisionPerTarget(byIndex);
  for (const duplicate of unique.duplicates) {
    errors.push("candidate " + duplicate.index + ": target_id " + duplicate.targetId + " 已被 candidate " + duplicate.owner + " 的决策占用");
  }
  return { decisions: unique.decisions, errors, duplicates: unique.duplicates };
}

export function mergeSourceTurns(existing, added) {
  const merged = [];
  for (const value of [...existing, ...added]) {
    const number = Number(value);
    if (Number.isInteger(number) && !merged.includes(number)) merged.push(number);
  }
  return merged;
}

/**
 * Run one distillation pass. Returns either {skipped: reason} or a stats object.
 * The caller owns scheduling, route resolution, and the LLM/embedder closures;
 * this class owns prompt -> validate -> retrieve -> reconcile -> apply.
 */
export class DistillEngine {
  constructor({ db, config = {}, callLlm, embed, logger = null, now = Date.now } = {}) {
    this.db = db;
    this.config = { ...DEFAULT_DISTILL_CONFIG, ...config };
    this.callLlm = callLlm;
    this.embed = embed;
    this.logger = logger;
    this.now = now;
  }

  warn(message) {
    this.logger?.warn?.(message);
  }

  async run({ sessionId = null, scope = "global", turns = [] } = {}) {
    const cfg = this.config;
    const window = buildWindow(turns, { maxCharsPerTurn: cfg.windowMaxCharsPerTurn, maxTotalChars: cfg.windowMaxTotalChars });
    // Carry the seq the window covered even when it is too thin to distill: the
    // caller must be able to move past a quiet stretch instead of re-reading it.
    if (knowledgeCharCount(window.text) < cfg.minWindowChars) return { skipped: "window-too-small", turns: turns.length, coveredSeq: window.coveredSeq };

    // Embedder first: never spend an extraction call when atoms cannot be
    // embedded or retrieved (missing models, broken ONNX session, ...).
    try {
      await this.embed([]);
    } catch (err) {
      return { skipped: "embedder-unavailable", error: String(err?.message ?? err) };
    }

    // Evidence is only what reached the prompt; unseen turns must stay pending.
    const sourceTurns = window.includedTurns.map((turn) => Number(turn.id)).filter(Number.isInteger);
    let facts = [];
    let attempts = 0;
    let rejectedCount = 0;
    let feedback = "";
    while (attempts <= cfg.retries) {
      attempts += 1;
      let output;
      try {
        output = await this.callLlm({
          kind: "extract",
          system: extractSystemPrompt({ maxChars: cfg.maxChars, maxFacts: cfg.maxFacts }),
          prompt: buildExtractionPrompt({ windowText: window.text, maxChars: cfg.maxChars, maxFacts: cfg.maxFacts, feedback }),
          maxTokens: cfg.extractMaxTokens,
        });
      } catch (err) {
        // A truncated extraction cannot succeed on a retry with the same budget;
        // consume this window so a deterministic max-tokens does not stall the
        // cursor forever. Other LLM failures stay transient.
        if (err?.code === "AUX_MAX_TOKENS") {
          return { skipped: "max-tokens", error: String(err?.message ?? err), attempts, coveredSeq: window.coveredSeq };
        }
        return { skipped: "llm-error", error: String(err?.message ?? err), attempts };
      }
      const parsed = parseFactsResponse(output?.text, { maxChars: cfg.maxChars, maxFacts: cfg.maxFacts });
      facts = parsed.facts;
      rejectedCount = parsed.rejected.length;
      const tooLong = parsed.rejected.filter((item) => item.reason === "too_long");
      if (!parsed.error && tooLong.length === 0) break;
      feedback = factFeedback(parsed);
      if (attempts > cfg.retries) {
        if (tooLong.length > 0) this.warn("memory: distillation dropped " + tooLong.length + " over-long fact(s)");
        break;
      }
    }
    if (facts.length === 0) return { skipped: "no-facts", attempts, rejected: rejectedCount, coveredSeq: window.coveredSeq };

    // Exact duplicates inside this batch never reach the reconciliation call.
    const deduped = [];
    const seen = new Set();
    for (const fact of facts) {
      const key = normalizeKnowledgeText(fact.text).toLowerCase();
      if (!key || seen.has(key)) continue;
      seen.add(key);
      deduped.push(fact);
    }
    facts = deduped.slice(0, cfg.maxFacts);
    if (facts.length === 0) return { skipped: "no-facts", attempts, coveredSeq: window.coveredSeq };

    let vectors;
    try {
      vectors = await this.embed(facts.map((fact) => knowledgeEmbeddingText(fact)));
    } catch (err) {
      return { skipped: "embedder-unavailable", error: String(err?.message ?? err), attempts };
    }
    if (!Array.isArray(vectors) || vectors.length !== facts.length) {
      return { skipped: "embedder-unavailable", error: "embedding count mismatch", attempts };
    }

    const candidates = facts.map((fact, index) => {
      const hash = knowledgeHash(scope, fact.text);
      const existing = findKnowledgeByHash(this.db, hash);
      const neighborScopes = [...new Set([scope, "global"].filter(Boolean))];
      const neighbors = existing ? [] : searchKnowledge(this.db, { queryVec: vectors[index], scopes: neighborScopes, embedVer: cfg.embedVer, k: cfg.neighbors });
      return {
        index,
        text: fact.text,
        context: fact.context ?? null,
        type: fact.type,
        importance: fact.importance,
        hash,
        existing: existing ? { id: existing.id, text: existing.text } : null,
        neighbors,
        vector: vectors[index],
      };
    });

    const pending = candidates.filter((candidate) => !candidate.existing);
    // Only candidates with neighbours can need UPDATE/DELETE/NOOP. A candidate
    // with no neighbour has no target to rewrite or delete; sending it to the
    // reconciliation model lets a NOOP silently drop a new fact. Keep the
    // batch-level fast path for the common all-new case and add no-neighbour
    // candidates directly below.
    const pendingWithNeighbors = pending.filter((candidate) => candidate.neighbors.length > 0);
    const decisions = new Map();
    // One trace per rejected duplicate decision, whatever attempt reported it.
    const duplicateTargets = new Map();
    let decisionAttempts = 0;
    if (pendingWithNeighbors.length > 0) {
      let decisionFeedback = "";
      while (decisionAttempts <= cfg.retries) {
        decisionAttempts += 1;
        let output;
        try {
          output = await this.callLlm({
            kind: "decide",
            system: decideSystemPrompt({ maxChars: cfg.maxChars }),
            prompt: buildDecisionPrompt({ candidates: pendingWithNeighbors, maxChars: cfg.maxChars, feedback: decisionFeedback }),
            maxTokens: cfg.decideMaxTokens,
          });
        } catch (err) {
          if (err?.code === "AUX_MAX_TOKENS") {
            return { skipped: "max-tokens", error: String(err?.message ?? err), attempts: attempts + decisionAttempts, coveredSeq: window.coveredSeq };
          }
          return { skipped: "llm-error", error: String(err?.message ?? err), attempts: attempts + decisionAttempts };
        }
        const parsed = parseDecisionsResponse(output?.text, { candidates: pendingWithNeighbors, maxChars: cfg.maxChars });
        if (parsed.decisions) {
          for (const [key, value] of parsed.decisions) decisions.set(key, value);
        }
        for (const duplicate of parsed.duplicates) duplicateTargets.set(duplicate.index, duplicate);
        if (parsed.errors.length === 0) break;
        decisionFeedback = parsed.errors.slice(0, 5).join("；");
        if (decisionAttempts > cfg.retries) break;
      }
    }

    // Retries merge decision maps, so a target can be claimed twice even when
    // every single response passed the per-response check.
    const unique = firstDecisionPerTarget(decisions);
    for (const duplicate of unique.duplicates) duplicateTargets.set(duplicate.index, duplicate);
    for (const duplicate of duplicateTargets.values()) {
      this.warn("memory: distillation ignored duplicate target decision: candidate " + duplicate.index + " -> " + duplicate.targetId + " (owned by candidate " + duplicate.owner + ")");
    }

    const ops = buildKnowledgeOps(candidates, unique.decisions);

    // Embedding UPDATE rewrites before the transaction: ONNX work must not run
    // while the SQLite write lock is held.
    const updates = ops.filter((op) => op.kind === "UPDATE");
    if (updates.length > 0) {
      let updateVectors = null;
      try {
        const updateTexts = updates.map((op) => {
          const target = getKnowledge(this.db, op.decision.targetId);
          const context = Object.prototype.hasOwnProperty.call(op.decision, "context") ? op.decision.context : target?.context ?? null;
          return knowledgeEmbeddingText({ text: op.decision.text, context });
        });
        updateVectors = await this.embed(updateTexts);
      } catch {
        updateVectors = null;
      }
      if (Array.isArray(updateVectors) && updateVectors.length === updates.length) {
        updates.forEach((op, index) => {
          op.newVec = updateVectors[index];
        });
      } else {
        for (const op of updates) {
          op.kind = "NOOP";
          op.reason = "embed-failed";
        }
      }
    }

    // An ADD decision may rewrite the candidate body, so the atom has to be
    // embedded from the final text (like UPDATE) instead of ranking wording that
    // is never stored. If that call fails the only vector left is the candidate's,
    // so the stored body has to fall back to the candidate as well: a decided
    // body with a candidate vector would make retrieval rank the wrong text.
    const addRewrites = ops
      .filter((op) => op.kind === "ADD" && op.decision)
      .map((op) => ({ op, body: addAtomBody(op) }))
      .filter((entry) => knowledgeEmbeddingText(entry.body) !== knowledgeEmbeddingText(entry.op.candidate));
    if (addRewrites.length > 0) {
      let addVectors = null;
      try {
        addVectors = await this.embed(addRewrites.map((entry) => knowledgeEmbeddingText(entry.body)));
      } catch {
        addVectors = null;
      }
      if (Array.isArray(addVectors) && addVectors.length === addRewrites.length) {
        addRewrites.forEach((entry, index) => {
          entry.op.newVec = addVectors[index];
        });
      } else {
        for (const entry of addRewrites) {
          entry.op.addBody = { text: entry.op.candidate.text, context: entry.op.candidate.context ?? null };
        }
        this.warn("memory: distillation kept the candidate body for " + addRewrites.length + " rewritten ADD decision(s): embedding the decided text failed");
      }
    }

    const stats = { facts: facts.length, added: 0, updated: 0, deleted: 0, noop: 0, attempts: attempts + decisionAttempts, model: cfg.model ?? null, coveredSeq: window.coveredSeq };
    this.db.exec("BEGIN IMMEDIATE");
    try {
      for (const op of ops) {
        const now = this.now();
        if (op.kind === "NOOP") {
          stats.noop += 1;
          continue;
        }
        if (op.kind === "ADD") {
          const body = op.addBody ?? addAtomBody(op);
          const result = insertKnowledge(this.db, {
            scope,
            text: body.text,
            context: body.context,
            maxChars: cfg.maxChars,
            type: op.candidate.type,
            importance: op.candidate.importance,
            sourceTurns,
            embedding: op.newVec ?? op.candidate.vector,
            embedVer: cfg.embedVer,
            now,
          });
          if (result.inserted) {
            stats.added += 1;
            recordKnowledgeAudit(this.db, { knowledgeId: result.id, op: "add", newText: body.text, model: cfg.model ?? null, ts: now });
          } else {
            stats.noop += 1;
          }
          continue;
        }
        if (op.kind === "UPDATE") {
          const target = getKnowledge(this.db, op.decision.targetId);
          if (!target || (target.scope !== scope && target.scope !== "global")) {
            stats.noop += 1;
            recordKnowledgeAudit(this.db, { knowledgeId: op.decision.targetId, op: "update", reason: "target-not-in-scope", model: cfg.model ?? null, ts: now });
            continue;
          }
          const update = {
            text: op.decision.text,
            maxChars: cfg.maxChars,
            sourceTurns: mergeSourceTurns(target.sourceTurns, sourceTurns),
            embedding: op.newVec ?? null,
            embedVer: cfg.embedVer,
            now,
          };
          if (Object.prototype.hasOwnProperty.call(op.decision, "context")) update.context = op.decision.context;
          const result = updateKnowledge(this.db, target.id, update);
          if (result.updated) {
            stats.updated += 1;
            recordKnowledgeAudit(this.db, { knowledgeId: target.id, op: "update", oldText: target.text, newText: result.text, model: cfg.model ?? null, ts: now });
          } else {
            stats.noop += 1;
          }
          continue;
        }
        if (op.kind === "DELETE") {
          const result = deleteKnowledge(this.db, op.decision.targetId);
          if (result.deleted) {
            stats.deleted += 1;
            recordKnowledgeAudit(this.db, { knowledgeId: op.decision.targetId, op: "delete", oldText: result.oldText, reason: op.decision.reason ?? null, model: cfg.model ?? null, ts: now });
          } else {
            stats.noop += 1;
          }
        }
      }
      this.db.exec("COMMIT");
    } catch (err) {
      this.db.exec("ROLLBACK");
      throw err;
    }
    return stats;
  }
}
