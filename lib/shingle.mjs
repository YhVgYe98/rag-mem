// Pure text-similarity primitives shared by retrieval and display dedupe.
//
// Two normalization policies intentionally coexist:
// - normalizeText preserves case and only collapses whitespace; history
//   passages are compared as written, so code and identifiers stay distinct.
// - normalizeDisplayText also applies NFKC and lowercases; knowledge atoms are
//   prose, and "Use pnpm" / "use pnpm" are the same statement.
//
// shingles() takes an already-normalized string. It works on Unicode code
// points, not UTF-16 code units, so emoji and other astral characters are not
// split. Strings shorter than the shingle width stay as one shingle; treating
// them as an empty set would make two different two-character passages look
// identical to Jaccard.

/** Collapse whitespace while preserving case. */
export function normalizeText(text) {
  return String(text ?? "").replace(/\s+/g, " ").trim();
}

/** Collapse whitespace, apply NFKC and lowercase for display-oriented prose. */
export function normalizeDisplayText(text) {
  return normalizeText(String(text ?? "").normalize("NFKC")).toLowerCase();
}

/** Build the set of overlapping n-character shingles. */
export function shingles(text, size = 3) {
  const chars = Array.from(String(text ?? ""));
  const width = Math.max(1, Math.trunc(Number(size) || 3));
  const out = new Set();
  if (chars.length === 0) return out;
  if (chars.length < width) {
    out.add(chars.join(""));
    return out;
  }
  for (let i = 0; i + width <= chars.length; i += 1) {
    out.add(chars.slice(i, i + width).join(""));
  }
  return out;
}

/** Jaccard overlap of two shingle sets. Two empty sets are "no evidence". */
export function jaccard(left, right) {
  if (left.size === 0 || right.size === 0) return 0;
  const [small, large] = left.size <= right.size ? [left, right] : [right, left];
  let shared = 0;
  for (const value of small) if (large.has(value)) shared += 1;
  return shared / (left.size + right.size - shared);
}
