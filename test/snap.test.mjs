import { test } from "node:test";
import assert from "node:assert/strict";

import { snapToNatural } from "../lib/snap.mjs";

const MARKER = "[code block truncated]";

// Every non-marker result is a plain slice of the input that still contains the
// requested span; marker results append a note but keep the same span.
function assertSpan(result, text, start, end, { marker = false } = {}) {
  assert.ok(result.start <= start, `start ${result.start} must not move past ${start}`);
  assert.ok(result.end >= end, `end ${result.end} must not move before ${end}`);
  assert.ok(result.start >= 0 && result.end <= text.length, "span must stay inside the text");
  assert.equal(typeof result.truncated, "boolean");
  if (marker) {
    assert.ok(result.text.startsWith(text.slice(result.start, result.end)));
    assert.ok(result.text.endsWith(MARKER));
  } else {
    assert.equal(result.text, text.slice(result.start, result.end));
  }
}

test("snapToNatural expands a span to its blank-line paragraph", () => {
  const first = "First paragraph line one.\nStill first paragraph.";
  const second = "Second paragraph about topic X.\nMore second paragraph.";
  const third = "Third paragraph.";
  const text = [first, second, third].join("\n\n");
  const start = text.indexOf("topic");
  const end = start + "topic".length;

  const result = snapToNatural(text, start, end, { minChars: 10 });

  assert.equal(result.start, text.indexOf(second));
  assert.equal(result.end, text.indexOf(second) + second.length);
  assert.equal(result.text, second);
  assert.equal(result.truncated, false);
  assertSpan(result, text, start, end);
});

test("snapToNatural expands a span that straddles two paragraphs", () => {
  const text = "Alpha one.\n\nBeta two.";
  const start = text.indexOf("one");
  const end = text.indexOf("Beta") + 2;

  const result = snapToNatural(text, start, end, { minChars: 0 });

  assert.equal(result.start, 0);
  assert.equal(result.end, text.length);
  assert.equal(result.text, text);
  assert.equal(result.truncated, false);
});

test("snapToNatural grows a short paragraph window until minChars is reached", () => {
  const paragraphs = ["A".repeat(100), "B".repeat(100), "C".repeat(100), "D".repeat(100), "E".repeat(100)];
  const text = paragraphs.join("\n\n");
  const start = text.indexOf("BBBB");

  const result = snapToNatural(text, start, start + 4, { minChars: 400, maxChars: 2000 });

  // Equal growth costs extend the tail first: B+C, then D, then E (408 chars).
  assert.equal(result.start, text.indexOf(paragraphs[1]));
  assert.equal(result.end, text.indexOf(paragraphs[4]) + paragraphs[4].length);
  assert.ok(result.text.length >= 400);
  assert.equal(result.truncated, false);
});

test("snapToNatural falls back to sentence ends when a paragraph exceeds maxChars", () => {
  const text = "Sentence one is here. Sentence two is here. Sentence three is here. Sentence four.";
  const start = text.indexOf("two");

  const result = snapToNatural(text, start, start + 3, { minChars: 0, maxChars: 60 });

  assert.equal(result.start, text.indexOf("Sentence two"));
  assert.equal(result.end, text.indexOf("Sentence two") + "Sentence two is here.".length);
  assert.equal(result.text, "Sentence two is here.");
  assert.equal(result.truncated, true);
});

test("snapToNatural keeps trailing quotes and brackets in a sentence cut", () => {
  const text = 'He said "Stop!" Then he left. Next one.';
  const start = text.indexOf("Then");

  const result = snapToNatural(text, start, start + 4, { minChars: 0, maxChars: 20 });

  assert.equal(result.text, "Then he left.");
});

test("snapToNatural does not end a sentence inside a decimal or version", () => {
  const text = "Version 1.2.3 of the tool works. Next sentence here.";
  const start = text.indexOf("works");

  const result = snapToNatural(text, start, start + 5, { minChars: 0, maxChars: 40 });

  assert.equal(result.text, "Version 1.2.3 of the tool works.");
  assert.equal(result.start, 0);
});

test("snapToNatural cuts CJK sentences at CJK terminators without spaces", () => {
  const text = "\u53e5\u5b50\u4e00\u3002\u53e5\u5b50\u4e8c\u3002\u53e5\u5b50\u4e09\u3002\u53e5\u5b50\u56db\u3002";
  const start = text.indexOf("\u5b50\u4e8c");

  const result = snapToNatural(text, start, start + 1, { minChars: 0, maxChars: 12 });

  assert.equal(result.text, "\u53e5\u5b50\u4e8c\u3002");
  assert.equal(result.start, 4);
  assert.equal(result.end, 8);
  assert.equal(result.truncated, true);
});

test("snapToNatural handles the CJK ! and ; terminators", () => {
  const text = "\u7b2c\u4e00\u53e5\uff01\u7b2c\u4e8c\u53e5\uff1b\u7b2c\u4e09\u53e5\uff1f";
  const start = text.indexOf("\u4e8c");

  const result = snapToNatural(text, start, start + 1, { minChars: 0, maxChars: 6 });

  assert.equal(result.text, "\u7b2c\u4e8c\u53e5\uff1b");
});

test("snapToNatural hard-cuts unpunctuated CJK text at maxChars", () => {
  const text = "\u4e2d\u6587\u6ca1\u6709\u6807\u70b9\u7b26\u53f7".repeat(40);
  const start = text.length / 2 - 5;
  const end = text.length / 2;

  const result = snapToNatural(text, start, end, { minChars: 0, maxChars: 60 });

  assert.equal(result.start, start);
  assert.equal(result.end, start + 60);
  assert.equal(result.text.length, 60);
  assert.equal(result.truncated, true);
});

test("snapToNatural hard-cuts an unpunctuated ASCII span at a word boundary", () => {
  const text = "alpha beta gamma delta epsilon zeta eta theta ".repeat(30);
  const start = text.indexOf("gamma", 200);
  const end = start + 5;

  const result = snapToNatural(text, start, end, { minChars: 0, maxChars: 100 });

  assert.ok(result.end - result.start <= 100);
  assert.ok(result.end - result.start > 50, "a hard cut should still use most of the cap");
  assert.ok(!/\s/.test(result.text.slice(-1)), "the cut must not leave a trailing space");
  assert.ok(/\s/.test(text[result.end]), "the cut must land on a whitespace boundary");
  assert.equal(result.truncated, true);
});

test("snapToNatural hard-cuts a span wider than maxChars", () => {
  const text = "x".repeat(1000);

  const result = snapToNatural(text, 100, 500, { minChars: 0, maxChars: 100 });

  assert.equal(result.start, 100);
  assert.equal(result.end, 200);
  assert.equal(result.text, "x".repeat(100));
  assert.equal(result.truncated, true);
});

test("snapToNatural fills maxChars when the hit itself is wider", () => {
  const text = "Intro sentence. " + "word ".repeat(100);

  const result = snapToNatural(text, 0, 300, { minChars: 0, maxChars: 100 });

  assert.equal(result.start, 0);
  assert.ok(result.end - result.start >= 50, "must not collapse to the early sentence boundary");
  assert.ok(result.end - result.start <= 100);
  assert.equal(result.text, text.slice(result.start, result.end));
  assert.equal(result.truncated, true);
});

test("snapToNatural keeps a fenced code block whole", () => {
  const text = "Intro text here.\n\n```js\nconst a = 1;\nconst b = 2;\n```\n\nOutro text here.";
  const start = text.indexOf("const b");

  const result = snapToNatural(text, start, start + 5, { minChars: 10 });

  assert.equal(result.start, text.indexOf("```js"));
  assert.equal(result.text, "```js\nconst a = 1;\nconst b = 2;\n```\n");
  assert.equal(result.truncated, false);
});

test("snapToNatural extends a span ending inside a fence to the closing fence", () => {
  const text = "Intro.\n\nBefore code.\n```py\nprint(1)\nprint(2)\n```\n\nAfter code.";
  const start = text.indexOf("Before");
  const end = text.indexOf("print(1)") + 3;

  const result = snapToNatural(text, start, end, { minChars: 0 });

  assert.equal(result.text, "Before code.\n```py\nprint(1)\nprint(2)\n```\n");
  assert.equal(result.start, text.indexOf("Before code."));
  assertSpan(result, text, start, end);
});

test("snapToNatural keeps the fence opening line and marks wide code as truncated", () => {
  const intro = "y".repeat(200) + " snippet:";
  const code = Array.from({ length: 60 }, (_, index) => `const v${index} = ${index};`).join("\n");
  const text = intro + "\n```js\n" + code + "\n```\n";
  const start = text.indexOf("snippet");
  const end = start + "snippet".length;

  const result = snapToNatural(text, start, end, { minChars: 0, maxChars: 100 });

  assert.equal(result.start, start);
  assert.equal(result.end, text.indexOf("```js") + "```js\n".length);
  assert.equal(result.text, "snippet:\n```js\n" + MARKER);
  assert.equal(result.truncated, true);
  // This is the documented exception to "text is the exact slice".
  assert.notEqual(result.text, text.slice(result.start, result.end));
  assertSpan(result, text, start, end, { marker: true });
});

test("snapToNatural cuts a fence wider than maxChars at a whole code line", () => {
  const code = Array.from({ length: 80 }, (_, index) => `const value${index} = ${index};`).join("\n");
  const text = "```js\n" + code + "\n```\n";
  const start = text.indexOf("const value40");

  const result = snapToNatural(text, start, start + 9, { minChars: 0, maxChars: 200 });

  assert.equal(result.truncated, true);
  assert.ok(result.text.endsWith(";"), "the cut lands after a complete code line");
  assert.equal(text[result.end], "\n");
  assertSpan(result, text, start, start + 9);
});

test("snapToNatural keeps a markdown table row group whole", () => {
  const table = ["| name | value |", "| --- | --- |", "| alpha | 1 |", "| beta | 2 |", "| gamma | 3 |"];
  const text = "Before text.\n\n" + table.join("\n") + "\n\nAfter text.";
  const start = text.indexOf("beta");

  const result = snapToNatural(text, start, start + 4, { minChars: 10 });

  assert.equal(result.start, text.indexOf("| name"));
  assert.equal(result.text, table.join("\n") + "\n");
  assert.equal(result.truncated, false);
});

test("snapToNatural cuts a markdown table at a whole row under cap pressure", () => {
  const table = ["| name | value |", "| --- | --- |", "| alpha | 1 |", "| beta | 2 |", "| gamma | 3 |"];
  const text = "Before text.\n\n" + table.join("\n") + "\n\nAfter text.";
  const start = text.indexOf("beta");

  const result = snapToNatural(text, start, start + 4, { minChars: 0, maxChars: 20 });

  assert.equal(result.text, "beta | 2 |");
  assert.equal(text[result.end], "\n", "the cut lands before the next row");
  assert.equal(result.truncated, true);
});

test("snapToNatural returns the whole text when the span covers it", () => {
  const text = "Short text. Two sentences.";

  const result = snapToNatural(text, 0, text.length, { minChars: 10 });

  assert.deepEqual(result, { start: 0, end: text.length, text, truncated: false });
});

test("snapToNatural returns an empty span for empty text", () => {
  assert.deepEqual(snapToNatural("", 0, 0), { start: 0, end: 0, text: "", truncated: false });
});

test("snapToNatural clamps offsets and tolerates a reversed span", () => {
  const text = "Para one.\n\nPara two.";

  const reversed = snapToNatural(text, 15, 5, { minChars: 10 });
  assert.equal(reversed.start, 0);
  assert.equal(reversed.end, text.length);
  assert.equal(reversed.text, text);

  const clamped = snapToNatural(text, -10, 999, { minChars: 10 });
  assert.equal(clamped.start, 0);
  assert.equal(clamped.end, text.length);
});

test("snapToNatural expands a zero-width span like any other hit", () => {
  const text = "Para one.\n\nPara two.";

  const result = snapToNatural(text, 6, 6, { minChars: 0 });

  assert.equal(result.start, 0);
  assert.equal(result.end, "Para one.".length);
  assert.equal(result.text, "Para one.");
  assert.equal(result.truncated, false);
});

test("snapToNatural handles CRLF text without leaving carriage returns", () => {
  const text = "Line one is long.\r\nLine two still first para.\r\n\r\nSecond para here.\r\n\r\nThird para.";
  const start = text.indexOf("still");

  const result = snapToNatural(text, start, start + 5, { minChars: 10 });

  assert.equal(result.text, "Line one is long.\r\nLine two still first para.");
  assert.ok(!result.text.endsWith("\r"));
  assert.equal(result.start, 0);
  assert.equal(result.end, text.indexOf("Line two") + "Line two still first para.".length);
});

test("snapToNatural clamps minChars to maxChars", () => {
  const text = "Sentence one is here. Sentence two is here.";
  const start = text.indexOf("two");

  const result = snapToNatural(text, start, start + 3, { minChars: 5000, maxChars: 40 });

  assert.equal(result.text, "Sentence two is here.");
  assert.ok(result.text.length <= 40);
});

test("snapToNatural uses 400/2000 char defaults", () => {
  const text = "a".repeat(3000);
  const result = snapToNatural(text, 1000, 1010);

  assert.equal(result.truncated, true);
  assert.ok(result.end - result.start <= 2000);
  assert.ok(result.start <= 1000 && result.end >= 1010);
});
