// Pure parsing/splitting helpers for the Hindsight cold-start import.
//
// Hindsight stores two different shapes:
// - mental-model pages: long markdown knowledge, split into <=maxChars atoms;
// - conversation documents: dsh sessions as JSONL ({role,content,timestamp}) and
//   Hermes platform transcripts whose lines are JSON arrays of message pairs
//   ([[ {role:"user",...}, {role:"assistant",...} ]]).
// Keeping these functions pure makes the import testable without the service.

const ROLE_PREFIX = /^(?:user|assistant|human|ai|bot)\s*:\s*/i;

function stripRolePrefix(text) {
  return String(text).replace(ROLE_PREFIX, "");
}

function contentText(value) {
  if (typeof value === "string") return value;
  if (Array.isArray(value)) {
    return value
      .filter((block) => block && block.type === "text" && typeof block.text === "string")
      .map((block) => block.text)
      .join("\n");
  }
  return "";
}

function roleOf(message) {
  const role = String(message?.role ?? "").toLowerCase();
  if (role === "user" || role === "human") return "user";
  if (role === "assistant" || role === "ai" || role === "bot") return "assistant";
  return "other";
}

function timestampOf(message) {
  const value = message?.timestamp;
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string") {
    const ms = Date.parse(value);
    return Number.isFinite(ms) ? ms : null;
  }
  return null;
}

/**
 * Collapse one ordered message list into turns: a user message opens a turn and
 * assistant messages up to the next user message append to it. System/action
 * messages are ignored, matching the live capture rule (tool output never enters
 * the memory text).
 */
export function messagesToTurns(messages, { stripPrefixes = false } = {}) {
  const turns = [];
  let current = null;
  const flush = () => {
    if (!current) return;
    const user = current.user.trim();
    const asst = current.asst.join("\n\n").trim();
    if (user || asst) turns.push({ user, asst, ts: current.ts });
    current = null;
  };
  for (const message of messages) {
    const role = roleOf(message);
    if (role === "other") continue;
    let text = contentText(message.content);
    if (stripPrefixes) text = stripRolePrefix(text);
    text = String(text);
    if (role === "user") {
      flush();
      if (!text.trim()) continue;
      current = { user: text, asst: [], ts: timestampOf(message) };
      continue;
    }
    if (current) {
      if (text.trim()) current.asst.push(text);
    }
  }
  flush();
  return turns;
}

/** dsh Hindsight documents: one JSON object per line. */
export function parseDshDocument(text) {
  const messages = [];
  for (const line of String(text).split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    let parsed;
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      return null;
    }
    if (parsed && typeof parsed === "object" && typeof parsed.role === "string") messages.push(parsed);
  }
  if (messages.length === 0) return null;
  const turns = messagesToTurns(messages);
  return turns.length > 0 ? { kind: "dsh", turns } : null;
}

/** Hermes platform documents: each line is a JSON array of message arrays. */
export function parseHermesDocument(text) {
  const messages = [];
  let lines = 0;
  for (const line of String(text).split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    let parsed;
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      continue;
    }
    lines += 1;
    const inner = Array.isArray(parsed) && Array.isArray(parsed[0]) ? parsed[0] : parsed;
    if (!Array.isArray(inner)) continue;
    for (const message of inner) {
      if (message && typeof message === "object" && typeof message.role === "string") messages.push(message);
    }
  }
  if (messages.length === 0 || lines === 0) return null;
  const turns = messagesToTurns(messages, { stripPrefixes: true });
  return turns.length > 0 ? { kind: "hermes", turns } : null;
}

/**
 * Decide which parser applies by trying dsh JSONL first, then the Hermes
 * line-array format; notes and backfills simply yield null.
 */
export function parseConversationDocument(text) {
  const dsh = parseDshDocument(text);
  if (dsh) return dsh;
  return parseHermesDocument(text);
}

function pageType(name) {
  const value = String(name).toLowerCase();
  if (value.includes("decision") || value.includes("initiative")) return "decision";
  if (value.includes("convention")) return "procedure";
  return "fact";
}

export { pageType };

const CHAR_COUNT = (text) => Array.from(text).length;

function hardSlice(text, maxChars) {
  const pieces = [];
  let buffer = "";
  for (const char of text) {
    buffer += char;
    if (Array.from(buffer).length >= maxChars) {
      pieces.push(buffer);
      buffer = "";
    }
  }
  if (buffer.trim()) pieces.push(buffer);
  return pieces;
}

function splitAtWords(text, maxChars) {
  const words = text.split(/\s+/).filter(Boolean);
  const pieces = [];
  let buffer = "";
  for (const word of words) {
    const joined = buffer ? buffer + " " + word : word;
    if (CHAR_COUNT(joined) <= maxChars) {
      buffer = joined;
      continue;
    }
    if (buffer) pieces.push(buffer);
    if (CHAR_COUNT(word) > maxChars) {
      // A single unbroken run (URL, path, very long token) must still respect
      // the cap; hard-slice it instead of emitting an over-long atom.
      pieces.push(...hardSlice(word, maxChars));
      buffer = "";
      continue;
    }
    buffer = word;
  }
  if (buffer) pieces.push(buffer);
  return pieces;
}

/**
 * Split one over-long sentence at clause punctuation first (so pieces start at
 * natural boundaries), then at word boundaries for Latin text, and hard-slice
 * only when the clause is a single unbroken CJK run.
 */
function splitLongSentence(sentence, maxChars) {
  const clauses = sentence.split(/(?<=[\u3002\uFF01\uFF1F!?\uFF1B;\uFF0C,\u3001\uFF1A:])\s*/).map((part) => part.trim()).filter(Boolean);
  const pieces = [];
  let buffer = "";
  const pushBuffer = () => {
    if (buffer) pieces.push(buffer);
    buffer = "";
  };
  for (const clause of clauses) {
    const joined = buffer ? buffer + clause : clause;
    if (CHAR_COUNT(joined) <= maxChars) {
      buffer = joined;
      continue;
    }
    pushBuffer();
    if (CHAR_COUNT(clause) <= maxChars) {
      buffer = clause;
      continue;
    }
    const spaced = /[A-Za-z]/.test(clause) && /\s/.test(clause);
    const subPieces = spaced ? splitAtWords(clause, maxChars) : hardSlice(clause, maxChars);
    for (const piece of subPieces) pieces.push(piece);
  }
  pushBuffer();
  return pieces;
}

/**
 * Split a mental-model page into <=maxChars atoms. Headings, code fences, table
 * rows and separator lines are dropped: they carry structure, not a standalone
 * fact. Bullets/emphasis/links are flattened so each atom reads as one sentence.
 */
export function splitKnowledgeContent(content, options = {}) {
  const maxChars = Number(options.maxChars ?? 100);
  const minChars = Number(options.minChars ?? 8);
  const atoms = [];
  let inFence = false;
  const flush = (buffer) => {
    let value = buffer.trim();
    if (!value) return;
    if (CHAR_COUNT(value) < minChars) return;
    let first = Array.from(value)[0] ?? "";
    // Fragments that continue a sentence ("the A-share ...") are still useful
    // as retrieval phrases; capitalise them. Fragments starting with closing
    // punctuation carry no standalone meaning, so drop those.
    if (/[a-z]/.test(first)) {
      value = first.toUpperCase() + value.slice(first.length);
      first = value[0];
    }
    if (/[)\uFF09\]\u3011,，.。;；:：、]/.test(first)) return;
    value = value.replace(/[，,、；;：:]\s*$/u, "").trim();
    if (!value) return;
    atoms.push(value);
  };
  for (const rawLine of String(content).split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    if (line.startsWith("~~~") || line.startsWith("\u0060\u0060\u0060")) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;
    if (/^#{1,6}\s/.test(line)) continue;
    if (/^[-*_]{3,}$/.test(line)) continue;
    if (/^\|.*\|$/.test(line)) continue;
    let text = line
      .replace(/^[-*+]\s+/, "")
      .replace(/^\d{1,3}[.)]\s+/, "")
      .replace(/^>\s+/, "")
      .replace(/\*\*([^*]+)\*\*/g, "$1")
      .replace(/\u0060([^\u0060]+)\u0060/g, "$1")
      .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
      .trim();
    if (!text) continue;
    let buffer = "";
    for (const sentence of text.split(/(?<=[\u3002\uFF01\uFF1F!?\uFF1B;])\s*/).map((part) => part.trim()).filter(Boolean)) {
      if (CHAR_COUNT(sentence) > maxChars) {
        flush(buffer);
        buffer = "";
        for (const piece of splitLongSentence(sentence, maxChars)) flush(piece);
        continue;
      }
      const joined = buffer ? buffer + sentence : sentence;
      if (CHAR_COUNT(joined) > maxChars) {
        flush(buffer);
        buffer = sentence;
      } else {
        buffer = joined;
      }
    }
    flush(buffer);
  }
  return atoms;
}
