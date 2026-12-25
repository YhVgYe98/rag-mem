// Pure helpers over the append-only session event log. The plugin keeps its
// injection state in that log, so feeding it the visible view -- not just the
// raw event list -- is what makes rewind and compaction behave correctly.

const DEFAULT_CONVERSATIONAL = new Set(["user", "agent-message"]);
const TURN_MARK = /\[turn:(\d+)\]/g;

function textOf(message) {
  if (!message || !Array.isArray(message.content)) return "";
  return message.content.filter((b) => b && b.type === "text").map((b) => b.text).join("\n");
}

/** Seq ranges replaced by any surfaceOp='replace' event (rewind or compaction). */
export function hiddenRanges(log) {
  const ranges = [];
  if (!Array.isArray(log)) return ranges;
  for (const event of log) {
    const op = event?.surfaceOp;
    if (!op || op.op !== "replace") continue;
    const start = Number(op.startSeq);
    const end = Number(op.endSeq);
    if (Number.isInteger(start) && Number.isInteger(end) && start <= end) ranges.push([start, end]);
  }
  return ranges;
}

/** True when an event seq sits inside a replaced (no longer visible) range. */
export function isHidden(seq, ranges) {
  const value = Number(seq);
  if (!Number.isInteger(value)) return false;
  for (const [start, end] of ranges) {
    if (value >= start && value <= end) return true;
  }
  return false;
}

/**
 * Read the injection state off the visible session log: whether this session
 * was seeded and which turns its memory blocks and tool calls already served.
 * Hidden blocks (rewound or compacted away) do not count -- if the model can no
 * longer see the block, the session is seeded again on the next turn.
 */
export function injectionState(log, options = {}) {
  const { ranges = hiddenRanges(log), kind = "memory" } = options;
  const ids = new Set();
  const knowledgeIds = new Set();
  let seeded = false;
  let humanTurns = 0;
  let knowledgeAt = null;
  let rawAt = null;
  let lastInjectionAt = null;
  let latestMemorySource = null;
  if (!Array.isArray(log)) {
    return { seeded, ids, knowledgeIds, humanTurns, knowledgeAt, rawAt, lastInjectionAt, knowledgePending: false, knowledgePendingSource: null, startupPending: false };
  }
  for (let i = log.length - 1; i >= 0; i--) {
    const event = log[i];
    // turnIndex is a durable absolute position for the knowledge refresh
    // cycle. Count every conversational user message, including one hidden by
    // rewind/compaction: a visible-only count jumps backwards after old turns
    // are hidden, which would make knowledgeAt look permanently in the future.
    if (event?.type === "user/message" && DEFAULT_CONVERSATIONAL.has(event.data?.source?.kind)) humanTurns++;
    if (isHidden(event?.seq, ranges)) continue;
    // Tool results carry tool-private metadata persisted by the harness
    // (presentationMeta), so what the manual tool served survives restarts.
    const toolMeta = event?.data?.meta;
    if (toolMeta && Array.isArray(toolMeta.turns)) {
      for (const id of toolMeta.turns) ids.add(Number(id));
    }
    if (toolMeta && Array.isArray(toolMeta.knowledge)) {
      for (const id of toolMeta.knowledge) if (typeof id === "string" && id) knowledgeIds.add(id);
    }
    if (event?.type !== "user/message" || event.data?.source?.kind !== kind) continue;
    seeded = true;
    const source = event.data.source;
    if (!latestMemorySource) latestMemorySource = source;
    const recorded = source.turns;
    if (Array.isArray(recorded)) {
      for (const id of recorded) ids.add(Number(id));
    } else {
      // blocks written before the ids moved into the message envelope
      for (const match of textOf(event.data).matchAll(TURN_MARK)) ids.add(Number(match[1]));
    }
    // Distilled knowledge travels in the same envelope under `knowledge`;
    // remember the atom ids so later turns don't inject the same atom twice.
    const recordedKnowledge = source.knowledge;
    if (Array.isArray(recordedKnowledge)) {
      for (const id of recordedKnowledge) if (typeof id === "string" && id) knowledgeIds.add(id);
    }
    // Newer blocks carry an absolute human-turn index. Read the newest value;
    // older blocks only fill in when no newer block recorded one.
    const recordedAt = Number(source.knowledgeAt);
    if (knowledgeAt == null && Number.isInteger(recordedAt) && recordedAt >= 0) knowledgeAt = recordedAt;
    const recordedRawAt = Number(source.rawAt);
    if (rawAt == null && Number.isInteger(recordedRawAt) && recordedRawAt >= 0) rawAt = recordedRawAt;
    const recordedInjectionAt = Number(source.at);
    if (lastInjectionAt == null && Number.isInteger(recordedInjectionAt) && recordedInjectionAt >= 0) lastInjectionAt = recordedInjectionAt;
  }
  const knowledgePending = latestMemorySource?.knowledgePending === true;
  const knowledgePendingSource = knowledgePending && typeof latestMemorySource?.knowledgePendingSource === "string"
    ? latestMemorySource.knowledgePendingSource
    : null;
  const startupPending = latestMemorySource?.startupPending === true;
  return { seeded, ids, knowledgeIds, humanTurns, knowledgeAt, rawAt, lastInjectionAt, knowledgePending, knowledgePendingSource, startupPending };
}

/** Tail of the last visible assistant reply, used as an anchor for short prompts. */
export function lastAssistantTail(log, maxChars = 600, ranges = hiddenRanges(log)) {
  if (!Array.isArray(log)) return "";
  for (let i = log.length - 1; i >= 0; i--) {
    const event = log[i];
    if (isHidden(event?.seq, ranges)) continue;
    if (event?.type !== "assistant/message") continue;
    const text = textOf(event.data?.message).trim();
    if (!text) continue;
    return text.length > maxChars ? text.slice(-maxChars) : text;
  }
  return "";
}

/** True for the synthetic user message dsh appends when a turn is rewound. */
export function isRewindMarker(event) {
  return event?.type === "user/message"
    && event.data?.source?.kind === "dsh-rewind"
    && event.surfaceOp?.op === "replace";
}

/**
 * Turn keys (user message ids) of the conversational messages hidden by the
 * rewind marker's replaced range. These are what the store marks as rewound.
 */
export function userMessagesInRange(log, startSeq, endSeq, conversational = DEFAULT_CONVERSATIONAL) {
  const start = Number(startSeq);
  const end = Number(endSeq);
  const keys = [];
  if (!Array.isArray(log) || !Number.isInteger(start) || !Number.isInteger(end) || start > end) return keys;
  const seen = new Set();
  for (const event of log) {
    if (event?.type !== "user/message") continue;
    const seq = Number(event.seq);
    if (!Number.isInteger(seq) || seq < start || seq > end) continue;
    const message = event.data;
    if (!conversational.has(message?.source?.kind)) continue;
    const key = message?.id;
    if (!key || seen.has(String(key))) continue;
    seen.add(String(key));
    keys.push(String(key));
  }
  return keys;
}

/** Recent visible conversation, used only as context for the auxiliary reviewer. */
export function recentConversation(log, { turns = 2, maxChars = 1600, ranges = hiddenRanges(log) } = {}) {
  if (!Array.isArray(log)) return "";
  const wanted = Math.max(1, Math.min(10, Math.trunc(Number(turns) || 2)));
  const events = [];
  for (const event of log) {
    if (isHidden(event?.seq, ranges)) continue;
    if (event?.type === "user/message" && DEFAULT_CONVERSATIONAL.has(event.data?.source?.kind)) {
      const text = textOf(event.data).trim();
      if (text) events.push({ role: "user", text });
      continue;
    }
    if (event?.type === "assistant/message") {
      const text = textOf(event.data?.message).trim();
      if (text) events.push({ role: "assistant", text });
    }
  }
  if (events.length === 0) return "";
  // Cut at the start of the wanted-th most recent user message. Slicing by
  // message count would leave an orphan assistant reply from an older round.
  const users = events.filter((event) => event.role === "user");
  const start = users.length > wanted ? events.indexOf(users[users.length - wanted]) : 0;
  const body = events.slice(start).map((event) => event.role + ": " + event.text).join("\n");
  const size = Math.max(1, Number(maxChars) || 1600);
  return body.length > size ? body.slice(-size) : body;
}
