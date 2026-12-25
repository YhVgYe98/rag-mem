// Natural-boundary expansion for injected memory evidence.
//
// snapToNatural(text, start, end) widens a retrieved chunk span so the injected
// text never starts or ends in the middle of a paragraph, a sentence, a fenced
// code block or a markdown table. Pure function: no I/O, no dependencies.

const DEFAULT_MIN_CHARS = 400;
const DEFAULT_MAX_CHARS = 2000;

// Appended after the opening fence line when the code block cannot fit.
const CODE_BLOCK_TRUNCATED = "[code block truncated]";

// Sentence terminators. CJK punctuation ends a sentence without a following
// space; "." only ends one when whitespace follows (see collectSentenceEnds),
// so decimals, versions and hostnames stay inside one sentence.
const CJK_TERMINATORS = new Set(["\u3002", "\uFF01", "\uFF1F", "\uFF1B"]);
const ASCII_TERMINATORS = new Set([".", "!", "?"]);
const SENTENCE_CLOSERS = new Set([
  '"',
  "'",
  "\u201D",
  "\u2019",
  ")",
  "]",
  "}",
  "\uFF09",
  "\u3011",
  "\u300D",
  "\u300F",
  "\u300B",
]);

/**
 * Expand the character span [start, end) of `text` outward to natural
 * boundaries so injected evidence never begins or ends mid-sentence.
 *
 * Boundary preference: blank-line paragraph boundary, then sentence end
 * (CJK . ! ? ; and ASCII . ! ? plus trailing quotes/brackets), then hard cut.
 * Fenced code blocks and markdown tables are never cut in the middle: the span
 * is extended to the closing fence / last table row instead.
 *
 * @param {string} text
 * @param {number} start inclusive character offset
 * @param {number} end exclusive character offset
 * @param {{minChars?: number, maxChars?: number}} [opts]
 * @returns {{start: number, end: number, text: string, truncated: boolean}}
 *   `truncated` is true when the span could not be expanded to the preferred
 *   paragraph boundary and was capped or cut by `maxChars`.
 *   `text` is `text.slice(start, end)` except when a code block wider than
 *   `maxChars` is met: only its opening fence line is kept and a
 *   "[code block truncated]" marker line is appended to `text`.
 */
export function snapToNatural(text, start, end, opts = {}) {
  if (typeof text !== "string") {
    throw new TypeError("snapToNatural: text must be a string");
  }

  const len = text.length;
  const maxChars = Math.max(1, intOption(opts.maxChars, DEFAULT_MAX_CHARS));
  const minChars = Math.min(Math.max(0, intOption(opts.minChars, DEFAULT_MIN_CHARS)), maxChars);

  let spanStart = clampInteger(start, 0, len);
  let spanEnd = clampInteger(end, 0, len);
  if (spanStart > spanEnd) {
    const swap = spanStart;
    spanStart = spanEnd;
    spanEnd = swap;
  }
  if (len === 0) {
    return { start: 0, end: 0, text: "", truncated: false };
  }

  const lines = splitLines(text);
  const fences = findFenceRegions(lines);
  const tables = findTableRegions(lines, fences);
  const regions = fences.concat(tables).sort((a, b) => a.start - b.start);
  const bounds = buildBoundaries(text, lines, regions);

  // The hit itself is wider than the cap: it cannot be expanded, only cut.
  if (spanEnd - spanStart > maxChars) {
    return makeSpan(text, spanStart, cappedEnd(text, spanStart, maxChars), true);
  }

  const paragraph = expandWindow(
    spanStart,
    spanEnd,
    bounds.paragraphStarts,
    bounds.paragraphEnds,
    minChars,
    maxChars,
  );
  if (paragraph !== null) {
    return makeSpan(text, paragraph.start, paragraph.end, false);
  }

  const sentence = expandWindow(
    spanStart,
    spanEnd,
    bounds.sentenceStarts,
    bounds.sentenceEnds,
    minChars,
    maxChars,
  );
  if (sentence !== null) {
    return makeSpan(text, sentence.start, sentence.end, true);
  }

  const hard = cappedWindow(text, spanStart, spanEnd, bounds, fences, maxChars);
  return makeSpan(text, hard.start, hard.end, true, hard.marker);
}

// --- span construction ------------------------------------------------------

/**
 * Cut position for a hit that is itself wider than the cap. The hit cannot be
 * kept whole, so fill the cap and land on a word/line boundary when possible;
 * snapping to an early sentence end would drop most of the retrieved chunk.
 */
function cappedEnd(text, spanStart, maxChars) {
  const cap = Math.min(text.length, spanStart + maxChars);
  const word = lastWhitespaceCut(text, spanStart + 1, cap);
  return word === null ? cap : word;
}

/**
 * Last-resort window for a hit that fits the cap but whose paragraph and
 * sentence expansions do not: keep the largest natural boundary that fits.
 */
function cappedWindow(text, spanStart, spanEnd, bounds, fences, maxChars) {
  const cap = Math.min(text.length, spanStart + maxChars);
  const fence = regionContaining(fences, cap);
  let end = null;
  let marker = false;

  // A fence wider than the cap that starts right where the hit ends: keep its
  // opening line and mark the code as dropped instead of cutting into it.
  if (fence !== null && spanEnd <= fence.openLineEnd && fence.openLineEnd <= cap) {
    end = fence.openLineEnd;
    marker = true;
  } else {
    end = largestAtMost(bounds.allEnds, cap, spanEnd);
    if (end === null) {
      end = largestAtMost(bounds.rawLineEnds, cap, spanEnd);
    }
    if (end === null) {
      // No boundary fits at all (e.g. a wall of CJK or a long unpunctuated
      // line): hard-cut at the cap, preferring not to split a word.
      end = lastWhitespaceCut(text, spanEnd, cap);
    }
    if (end === null) {
      end = cap;
    }
  }

  const minStart = Math.max(0, end - maxChars);
  let start = largestAtMost(bounds.allStarts, spanStart, minStart);
  if (start === null) {
    start = spanStart;
  }
  return { start, end, marker };
}

/** Cut position just before the last whitespace in [minEnd, capEnd], or null. */
function lastWhitespaceCut(text, minEnd, capEnd) {
  for (let index = capEnd - 1; index >= minEnd; index -= 1) {
    if (isWhitespace(text[index])) {
      return index;
    }
  }
  return null;
}

function makeSpan(text, start, end, truncated, appendMarker = false) {
  const body = text.slice(start, end);
  if (!appendMarker) {
    return { start, end, text: body, truncated };
  }
  const marked = body.endsWith("\n")
    ? body + CODE_BLOCK_TRUNCATED
    : body + "\n" + CODE_BLOCK_TRUNCATED;
  return { start, end, text: marked, truncated };
}

/**
 * Widen [spanStart, spanEnd) to the nearest start/end boundaries and grow the
 * window in both directions until `minChars` is reached. Returns null when
 * the nearest boundary window alone is wider than `maxChars`.
 */
function expandWindow(spanStart, spanEnd, starts, ends, minChars, maxChars) {
  const endIndex = lowerBound(ends, spanEnd);
  if (endIndex >= ends.length) {
    return null;
  }
  let start = largestAtMost(starts, spanStart, 0);
  if (start === null) {
    start = 0;
  }
  let end = ends[endIndex];
  if (end - start > maxChars) {
    return null;
  }

  while (end - start < minChars) {
    const previous = previousBoundary(starts, start);
    const next = nextBoundary(ends, end);
    const leftGain = previous === null ? Infinity : start - previous;
    const rightGain = next === null ? Infinity : next - end;
    let grown = false;
    // Grow on the cheaper side; on a tie extend the tail, which keeps more of
    // the answer following the hit.
    const candidates =
      rightGain <= leftGain
        ? [["right", rightGain], ["left", leftGain]]
        : [["left", leftGain], ["right", rightGain]];
    for (const [side, gain] of candidates) {
      if (!Number.isFinite(gain) || end - start + gain > maxChars) {
        continue;
      }
      if (side === "left") {
        start = previous;
      } else {
        end = next;
      }
      grown = true;
      break;
    }
    if (!grown) {
      break;
    }
  }
  return { start, end };
}

// --- text structure ---------------------------------------------------------

function splitLines(text) {
  const lines = [];
  const len = text.length;
  let start = 0;
  while (start < len) {
    const newline = text.indexOf("\n", start);
    const end = newline === -1 ? len : newline;
    let contentEnd = end;
    while (contentEnd > start && isWhitespace(text[contentEnd - 1])) {
      contentEnd -= 1;
    }
    lines.push({
      start,
      contentEnd,
      nlEnd: newline === -1 ? len : newline + 1,
      raw: text.slice(start, contentEnd),
      blank: contentEnd === start,
    });
    if (newline === -1) {
      break;
    }
    start = newline + 1;
  }
  return lines;
}

function findFenceRegions(lines) {
  const regions = [];
  let open = null;
  for (let index = 0; index < lines.length; index += 1) {
    const body = lines[index].raw.trim();
    if (!body.startsWith("```")) {
      continue;
    }
    if (open === null) {
      open = index;
      continue;
    }
    const opening = lines[open];
    regions.push({
      kind: "fence",
      start: opening.start,
      end: lines[index].nlEnd,
      openLineEnd: opening.nlEnd,
    });
    open = null;
  }
  if (open !== null) {
    // Unclosed fence: it runs to the end of the text.
    const opening = lines[open];
    regions.push({
      kind: "fence",
      start: opening.start,
      end: lines[lines.length - 1].nlEnd,
      openLineEnd: opening.nlEnd,
    });
  }
  return regions;
}

function findTableRegions(lines, fences) {
  const regions = [];
  let index = 0;
  while (index < lines.length) {
    if (!isTableRow(lines[index].raw)) {
      index += 1;
      continue;
    }
    const first = index;
    let last = index;
    while (index < lines.length && isTableRow(lines[index].raw)) {
      last = index;
      index += 1;
    }
    const region = { kind: "table", start: lines[first].start, end: lines[last].nlEnd };
    // A table inside a fence is already covered by the fence region.
    if (!fences.some((fence) => region.start < fence.end && fence.start < region.end)) {
      regions.push(region);
    }
  }
  return regions;
}

function isTableRow(raw) {
  const body = raw.trim();
  if (body.length < 2 || !body.includes("|")) {
    return false;
  }
  if (body.startsWith("|") && body.endsWith("|")) {
    return true;
  }
  // Separator rows such as "--- | ---" belong to the same group.
  return /^[-:| ]+$/.test(body) && body.includes("-");
}

function collectSentenceEnds(text, ends, starts) {
  const len = text.length;
  let index = 0;
  while (index < len) {
    const char = text[index];
    if (!CJK_TERMINATORS.has(char) && !ASCII_TERMINATORS.has(char)) {
      index += 1;
      continue;
    }
    let after = index + 1;
    while (
      after < len &&
      (CJK_TERMINATORS.has(text[after]) ||
        ASCII_TERMINATORS.has(text[after]) ||
        SENTENCE_CLOSERS.has(text[after]))
    ) {
      after += 1;
    }
    // "v1.2", "example.com" and "2.5ms" are not sentence ends.
    if (char === "." && after < len && !isWhitespace(text[after])) {
      index = after;
      continue;
    }
    ends.push(after);
    let next = after;
    while (next < len && isWhitespace(text[next])) {
      next += 1;
    }
    if (next < len) {
      starts.push(next);
    }
    index = after;
  }
}

// --- boundary sets ----------------------------------------------------------

function buildBoundaries(text, lines, regions) {
  const len = text.length;

  const paragraphStarts = [0];
  const paragraphEnds = [];
  let lineIndex = 0;
  while (lineIndex < lines.length) {
    if (lines[lineIndex].blank) {
      lineIndex += 1;
      continue;
    }
    paragraphStarts.push(lines[lineIndex].start);
    let contentEnd = lines[lineIndex].contentEnd;
    lineIndex += 1;
    while (lineIndex < lines.length && !lines[lineIndex].blank) {
      contentEnd = lines[lineIndex].contentEnd;
      lineIndex += 1;
    }
    paragraphEnds.push(contentEnd);
  }
  paragraphEnds.push(len);

  const sentenceStarts = [0];
  const sentenceEnds = [];
  collectSentenceEnds(text, sentenceEnds, sentenceStarts);
  sentenceEnds.push(len);

  // Block edges are valid cuts on either side, so both directions may use them.
  const blockEdges = [];
  for (const region of regions) {
    blockEdges.push(region.start, region.end);
  }

  const lineStarts = [0];
  const lineEnds = [len];
  for (const line of lines) {
    lineStarts.push(line.start);
    lineEnds.push(line.contentEnd);
  }

  const outsideBlocks = (positions) =>
    uniqueSorted(positions).filter((position) => regionContaining(regions, position) === null);

  return {
    paragraphStarts: outsideBlocks(paragraphStarts.concat(blockEdges)),
    paragraphEnds: outsideBlocks(paragraphEnds.concat(blockEdges)),
    sentenceStarts: outsideBlocks(sentenceStarts.concat(blockEdges)),
    sentenceEnds: outsideBlocks(sentenceEnds.concat(blockEdges)),
    allStarts: outsideBlocks(paragraphStarts.concat(sentenceStarts, lineStarts, blockEdges)),
    allEnds: outsideBlocks(paragraphEnds.concat(sentenceEnds, lineEnds, blockEdges)),
    rawLineEnds: uniqueSorted(lineEnds),
  };
}

// --- small helpers ----------------------------------------------------------

function regionContaining(regions, position) {
  for (const region of regions) {
    if (region.start >= position) {
      break;
    }
    if (position < region.end) {
      return region;
    }
  }
  return null;
}

function uniqueSorted(values) {
  const sorted = values.slice().sort((a, b) => a - b);
  const out = [];
  for (const value of sorted) {
    if (out.length === 0 || out[out.length - 1] !== value) {
      out.push(value);
    }
  }
  return out;
}

function lowerBound(values, target) {
  let low = 0;
  let high = values.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (values[middle] < target) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low;
}

function upperBound(values, target) {
  let low = 0;
  let high = values.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (values[middle] <= target) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low;
}

/** Largest value in [min, max], or null. */
function largestAtMost(values, max, min) {
  const index = upperBound(values, max) - 1;
  if (index < 0) {
    return null;
  }
  return values[index] >= min ? values[index] : null;
}

/** Largest value strictly below `value`, or null. */
function previousBoundary(values, value) {
  const index = lowerBound(values, value) - 1;
  return index >= 0 ? values[index] : null;
}

/** Smallest value strictly above `value`, or null. */
function nextBoundary(values, value) {
  const index = upperBound(values, value);
  return index < values.length ? values[index] : null;
}

function isWhitespace(char) {
  return (
    char === " " ||
    char === "\t" ||
    char === "\n" ||
    char === "\r" ||
    char === "\f" ||
    char === "\v" ||
    char === "\u00A0" ||
    char === "\u3000"
  );
}

function intOption(value, fallback) {
  if (value === undefined || value === null) {
    return fallback;
  }
  const number = Number(value);
  return Number.isFinite(number) ? Math.trunc(number) : fallback;
}

function clampInteger(value, low, high) {
  const number = Number(value);
  if (!Number.isFinite(number)) {
    return low;
  }
  return Math.min(high, Math.max(low, Math.trunc(number)));
}
