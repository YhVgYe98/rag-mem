import test from "node:test";
import assert from "node:assert/strict";
import { WINDOW, STRIDE, MIN_CHARS, isSubstantialWindow, splitTurn } from "../lib/chunks.mjs";

// The real hs-embed-1 tokenizer.json carries max_length=512 truncation, and
// tokenizers applies it inside encode() until disableTruncation() is called.
// The fake below mirrors that together with the code-point (not UTF-16) offsets
// tokenizers reports, so chunking can be tested without loading the model.
const FAKE_TRUNCATION = 512;

function fakeTokenizer() {
  let truncationLimit = FAKE_TRUNCATION;
  let disableCalls = 0;
  return {
    get disableCalls() {
      return disableCalls;
    },
    async encode(text) {
      const ids = [];
      const offsets = [];
      let cp = 0;
      for (const ch of text) {
        ids.push(ch.codePointAt(0));
        offsets.push([cp, cp + 1]);
        cp += 1;
      }
      const n = truncationLimit === null ? ids.length : Math.min(ids.length, truncationLimit);
      return {
        getIds: () => ids.slice(0, n),
        getOffsets: () => offsets.slice(0, n),
      };
    },
    disableTruncation() {
      disableCalls += 1;
      truncationLimit = null;
    },
  };
}

const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;

function assertExactSpans(text, chunks, window) {
  for (const chunk of chunks) {
    assert.equal(text.slice(chunk.char_start, chunk.char_end), chunk.text);
    assert.ok(chunk.ntok > 0 && chunk.ntok <= window, "ntok " + chunk.ntok);
    assert.doesNotMatch(chunk.text, LONE_SURROGATE);
  }
}

function assertCoversWholeText(text, chunks, window) {
  assert.ok(chunks.length > 0);
  assert.equal(chunks[0].char_start, 0);
  assert.equal(chunks[chunks.length - 1].char_end, text.length);
  for (let i = 1; i < chunks.length; i++) {
    assert.ok(chunks[i].char_start <= chunks[i - 1].char_end, "gap before window " + i);
  }
  assertExactSpans(text, chunks, window);
}

test("short windows are not worth embedding", () => {
  for (const text of ["继续", "可以", "yes", "no", "ok!", "好的。", "  继续  "]) {
    assert.equal(isSubstantialWindow(text), false, text);
  }
});

test("substantive windows pass", () => {
  for (const text of ["继续，另外把 mars5 的寄存器也改掉", "yes, and also update the docs", "0x244 改回 0x248 之后"]) {
    assert.equal(isSubstantialWindow(text), true, text);
  }
});

test("MIN_CHARS is eight and configurable", () => {
  assert.equal(MIN_CHARS, 8);
  assert.equal(isSubstantialWindow("12345678", 8), true);
  assert.equal(isSubstantialWindow("1234567", 8), false);
  assert.equal(isSubstantialWindow("1234567", 7), true);
});

test("turn text longer than the tokenizer truncation is chunked to the end", async () => {
  const text = "汉字".repeat(400);
  assert.ok(text.length > FAKE_TRUNCATION);
  const chunks = await splitTurn(text, fakeTokenizer());
  assertCoversWholeText(text, chunks, WINDOW);
  assert.ok(chunks.length >= Math.ceil(text.length / STRIDE) - 1, "windows " + chunks.length);
  for (const chunk of chunks) {
    assert.equal(chunk.text.length, chunk.ntok);
  }
});

test("truncation is disabled once per tokenizer instance", async () => {
  const tokenizer = fakeTokenizer();
  await splitTurn("第一段".repeat(200), tokenizer);
  await splitTurn("第二段".repeat(200), tokenizer);
  assert.equal(tokenizer.disableCalls, 1);
});

test("short turns with astral characters keep UTF-16 spans", async () => {
  const text = "汉".repeat(255) + "😀" + "汉".repeat(10);
  assert.ok(text.length < FAKE_TRUNCATION);
  const chunks = await splitTurn(text, fakeTokenizer());
  assertCoversWholeText(text, chunks, WINDOW);
  assert.equal(chunks[0].char_end, 257);
  assert.equal(chunks[0].text, "汉".repeat(255) + "😀");
});

test("astral characters keep exact UTF-16 spans and full emoji at window edges", async () => {
  const text = "汉".repeat(255) + "😀" + "汉".repeat(600) + "😀";
  const chunks = await splitTurn(text, fakeTokenizer());
  assertCoversWholeText(text, chunks, WINDOW);
  // The first window ends right after the emoji at code point 255, so its
  // char_end must be 257 in UTF-16 units, not the code-point index 256.
  assert.equal(chunks[0].char_start, 0);
  assert.equal(chunks[0].char_end, 257);
  assert.equal(chunks[0].text, "汉".repeat(255) + "😀");
  // The trailing emoji must survive the cut into the final window.
  assert.ok(chunks[chunks.length - 1].text.endsWith("😀"));
});

test("astral-heavy text maps every window boundary to UTF-16 indices", async () => {
  const text = "😀".repeat(300) + "汉".repeat(300);
  const chunks = await splitTurn(text, fakeTokenizer());
  assertCoversWholeText(text, chunks, WINDOW);
  assert.equal(chunks[0].char_end, 512);
  assert.equal(chunks[0].text, "😀".repeat(256));
  assert.equal(chunks[1].char_start, 448);
});
