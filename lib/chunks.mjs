// Turn text -> overlapping token windows. Windows are the unit that gets
// embedded; the turn stays the unit that gets ranked and injected.
export const WINDOW = 256;
export const STRIDE = 224;
const MIN_TOKENS = 16;

// A window that is only "继续"/"yes"/"ok" carries no evidence and pollutes the
// vector index: skip it at build time instead of filtering every query.
export const MIN_CHARS = 8;

/** True when the window holds enough text to be worth embedding. */
export function isSubstantialWindow(text, minChars = MIN_CHARS) {
  return String(text ?? "").trim().length >= minChars;
}

// The shared tokenizer ships a 512-token truncation, so encode() silently stops
// mid-turn and everything past it never reaches the index. Turning truncation
// off for the shared instance is safe: Embedder.encodeAll slices to maxTokens
// itself and Reranker fits pair texts to its own budget before encoding.
const UNTRUNCATED = new WeakSet();

function allowLongTurnEncoding(tokenizer) {
  if (UNTRUNCATED.has(tokenizer)) return;
  tokenizer.disableTruncation();
  UNTRUNCATED.add(tokenizer);
}

// tokenizers reports offsets in Unicode code points while text.slice() counts
// UTF-16 code units. Convert once per turn so a window boundary never lands
// inside a surrogate pair.
function codePointToUtf16Index(text, lastCodePoint) {
  const index = new Array(lastCodePoint + 1);
  let utf16 = 0;
  let cp = 0;
  for (const ch of text) {
    index[cp] = utf16;
    utf16 += ch.length;
    cp += 1;
    if (cp > lastCodePoint) break;
  }
  if (index[lastCodePoint] === undefined) index[lastCodePoint] = utf16;
  return index;
}

/**
 * Split one turn into windows of at most window tokens with stride overlap.
 * char spans point into the original text so the assembler can re-cut a natural
 * paragraph around a hit later.
 */
export async function splitTurn(text, tokenizer, { window = WINDOW, stride = STRIDE, minChars = MIN_CHARS } = {}) {
  allowLongTurnEncoding(tokenizer);
  const enc = await tokenizer.encode(text, null, { addSpecialTokens: false });
  const ids = enc.getIds();
  const offsets = enc.getOffsets();
  const n = ids.length;
  if (n === 0) return [];
  const starts = [];
  if (n <= window) starts.push(0);
  else {
    for (let s = 0; s + window < n; s += stride) starts.push(s);
    starts.push(n - window);
  }
  const toUtf16 = codePointToUtf16Index(text, offsets[n - 1][1]);
  const out = [];
  starts.forEach((s, idx) => {
    const e = Math.min(s + window, n);
    if (e - s < MIN_TOKENS && starts.length > 1) return;
    const charStart = toUtf16[offsets[s][0]];
    const charEnd = toUtf16[offsets[e - 1][1]];
    const part = text.slice(charStart, charEnd);
    if (!isSubstantialWindow(part, minChars)) return;
    out.push({
      idx,
      char_start: charStart,
      char_end: charEnd,
      ntok: e - s,
      text: part,
    });
  });
  return out;
}