// Best-effort secret redaction for recalled history. The archive keeps raw
// text on purpose; redaction happens only on the way out (injection and tool
// results), so a hit cannot paste a live credential into the model context.
const TOKEN = /(?<![A-Za-z0-9_-])(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})/g;
const BEARER = /(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}/gi;
const ASSIGNED = /((?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)\s*[=:]\s*)[^\s"'`]{4,}/gi;
const PRIVATE_KEY = /-----BEGIN(?: [A-Z0-9]+)? PRIVATE KEY-----[\s\S]*?-----END(?: [A-Z0-9]+)? PRIVATE KEY-----/g;

/** Replace obvious credentials with [REDACTED]; everything else is untouched. */
export function redactSecrets(text) {
  if (typeof text !== "string" || text === "") return text;
  return text
    .replace(PRIVATE_KEY, "[REDACTED PRIVATE KEY]")
    .replace(TOKEN, "[REDACTED]")
    .replace(BEARER, "$1[REDACTED]")
    .replace(ASSIGNED, "$1[REDACTED]");
}
