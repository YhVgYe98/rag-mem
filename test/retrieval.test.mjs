import { test } from "node:test";
import assert from "node:assert/strict";

import { aggregateByTurn, assemble, rankTurns, rerankCandidates, scoreChunks } from "../lib/retrieval.mjs";

function makeTurn(id, text) {
  return { id, harness: "dsh", session_id: "sess-1", ts: 1700000000000 + id, project: "proj", text };
}

function makeChunk(chunkId, turnId, score, charStart, charEnd, ntok = 256) {
  return {
    chunk_id: chunkId,
    turn_id: turnId,
    score,
    char_start: charStart,
    char_end: charEnd,
    ntok,
  };
}

function turnMap(turns) {
  return new Map(turns.map((turn) => [turn.id, turn]));
}

test("scoreChunks computes dot products into a Float32Array", () => {
  const query = new Float32Array([1, 0, 0]);
  const vecs = new Float32Array([1, 0, 0, 0, 1, 0, 0.6, 0.8, 0]);

  const scores = scoreChunks(query, vecs, 3, 3);

  assert.ok(scores instanceof Float32Array);
  assert.equal(scores.length, 3);
  assert.ok(Math.abs(scores[0] - 1) < 1e-6);
  assert.ok(Math.abs(scores[1]) < 1e-6);
  assert.ok(Math.abs(scores[2] - 0.6) < 1e-6);
});

test("scoreChunks handles n = 0 and rejects mismatched shapes", () => {
  const query = new Float32Array([1, 2]);
  assert.deepEqual(Array.from(scoreChunks(query, new Float32Array(0), 2, 0)), []);
  assert.throws(() => scoreChunks(query, new Float32Array(4), 2, 3), RangeError);
  assert.throws(() => scoreChunks(new Float32Array(1), new Float32Array(2), 2, 1), RangeError);
  assert.throws(() => scoreChunks(query, new Float32Array(2), 0, 1), RangeError);
});

test("aggregateByTurn keeps the best-scoring chunk per turn", () => {
  const chunks = [
    makeChunk(10, 1, 0.2, 0, 100),
    makeChunk(11, 1, 0.9, 224, 480),
    makeChunk(12, 2, 0.5, 0, 90),
    makeChunk(13, 2, 0.5, 0, 90),
  ];

  const best = aggregateByTurn(chunks);

  assert.equal(best.size, 2);
  assert.deepEqual(best.get(1), { score: 0.9, chunk_id: 11, char_start: 224, char_end: 480 });
  // A tie keeps the first chunk, which keeps results stable across runs.
  assert.deepEqual(best.get(2), { score: 0.5, chunk_id: 12, char_start: 0, char_end: 90 });
});

test("aggregateByTurn ignores chunks without a turn id", () => {
  const best = aggregateByTurn([
    null,
    { score: 1 },
    { turn_id: null, score: 1 },
    makeChunk(20, 7, 0.3, 1, 2),
  ]);

  assert.deepEqual([...best.keys()], [7]);
  assert.equal(aggregateByTurn([]).size, 0);
  assert.throws(() => aggregateByTurn(null), TypeError);
});

test("rankTurns orders by rerank score and feeds it aggregate order", async () => {
  const turnOne = makeTurn(1, "alpha answer");
  const turnTwo = makeTurn(2, "beta answer");
  const chunks = [makeChunk(1, 1, 0.9, 0, 5), makeChunk(2, 2, 0.5, 0, 4)];
  const calls = [];

  const ranked = await rankTurns({
    chunks,
    turnMeta: turnMap([turnOne, turnTwo]),
    pool: 10,
    query: "q",
    rerank: (pairs) => {
      calls.push(pairs);
      return [0.1, 0.95];
    },
  });

  assert.deepEqual(calls[0], [
    ["q", "alpha answer"],
    ["q", "beta answer"],
  ]);
  assert.deepEqual(ranked.map((entry) => entry.turn_id), [2, 1]);
  assert.equal(ranked[0].score, 0.95);
  assert.equal(ranked[0].aggregate_score, 0.5);
  assert.equal(ranked[0].chunk_id, 2);
});

test("rankTurns limits the pool and truncates turn text for the reranker", async () => {
  const turns = [makeTurn(1, "one two three"), makeTurn(2, "four five six"), makeTurn(3, "seven eight nine")];
  const chunks = [makeChunk(1, 1, 0.9, 0, 3), makeChunk(2, 2, 0.8, 0, 4), makeChunk(3, 3, 0.1, 0, 5)];
  let seen = null;

  const ranked = await rankTurns({
    chunks,
    turnMeta: turnMap(turns),
    pool: 2,
    query: "q",
    rerank: (pairs) => {
      seen = pairs;
      return [1, 2];
    },
  });

  assert.deepEqual(seen.map(([, text]) => text), ["one two three", "four five six"]);
  assert.deepEqual(ranked.map((entry) => entry.turn_id), [2, 1]);

  await rankTurns({
    chunks,
    turnMeta: turnMap(turns),
    pool: 3,
    query: "q",
    rerankMaxChars: 3,
    rerank: (pairs) => {
      seen = pairs;
      return [0, 0, 0];
    },
  });
  assert.deepEqual(seen.map(([, text]) => text), ["one", "fou", "sev"]);
});

test("rankTurns skips candidates without turn text", async () => {
  const turnMeta = new Map([
    [1, makeTurn(1, "has text")],
    [2, { id: 2, harness: "dsh" }],
  ]);
  const chunks = [makeChunk(1, 1, 0.9, 0, 5), makeChunk(2, 2, 0.8, 0, 4), makeChunk(3, 3, 0.7, 0, 4)];
  let seen = null;

  const ranked = await rankTurns({
    chunks,
    turnMeta,
    pool: 10,
    query: "q",
    rerank: (pairs) => {
      seen = pairs;
      return pairs.map(() => 1);
    },
  });

  assert.deepEqual(ranked.map((entry) => entry.turn_id), [1]);
  assert.equal(seen.length, 1);
});

test("rankTurns rejects a rerank result that does not match the pairs", async () => {
  const turns = [makeTurn(1, "first"), makeTurn(2, "second")];
  const chunks = [makeChunk(1, 1, 0.9, 0, 5), makeChunk(2, 2, 0.8, 0, 4)];

  await assert.rejects(
    rankTurns({ chunks, turnMeta: turnMap(turns), pool: 2, query: "q", rerank: () => [1] }),
    TypeError,
  );
  await assert.rejects(rankTurns({ chunks: [] }), TypeError);
});

test("rankTurns returns [] without calling rerank when nothing matches", async () => {
  let called = false;

  const ranked = await rankTurns({
    chunks: [],
    turnMeta: new Map(),
    pool: 5,
    query: "q",
    rerank: () => {
      called = true;
      return [];
    },
  });

  assert.deepEqual(ranked, []);
  assert.equal(called, false);
});

test("rerankCandidates orders by rerank score, keeps ties stable, and truncates", async () => {
  const candidates = [
    { id: "a", text: "alpha", score: 0.9 },
    { id: "b", text: "beta", score: 0.8 },
    { id: "c", text: "gamma", score: 0.7 },
  ];
  const result = await rerankCandidates({
    query: "q",
    candidates,
    render: (item) => item.text,
    rerank: () => [0.2, 0.9, 0.9],
    keep: 2,
  });

  assert.deepEqual(result.map((item) => item.id), ["b", "c"]);
  assert.equal(result[0].rerankScore, 0.9);
  assert.equal(result[0].score, 0.8);
  assert.deepEqual(candidates.map((item) => item.id), ["a", "b", "c"]);
});

test("rerankCandidates uses compareTie for equal rerank scores", async () => {
  const candidates = [
    { id: "a", text: "alpha", score: 0.1 },
    { id: "b", text: "beta", score: 0.9 },
  ];
  const result = await rerankCandidates({
    query: "q",
    candidates,
    render: (item) => item.text,
    rerank: () => [1, 1],
    compareTie: (left, right) => right.score - left.score,
  });

  assert.deepEqual(result.map((item) => item.id), ["b", "a"]);
});

test("rerankCandidates returns [] without calling rerank when there are no candidates", async () => {
  let called = false;
  const result = await rerankCandidates({
    candidates: [],
    rerank: () => {
      called = true;
      return [];
    },
  });

  assert.deepEqual(result, []);
  assert.equal(called, false);
});

test("rerankCandidates rejects a rerank result that does not match the pairs", async () => {
  await assert.rejects(
    rerankCandidates({
      candidates: [{ id: "a", text: "alpha" }, { id: "b", text: "beta" }],
      render: (item) => item.text,
      rerank: () => [1],
    }),
    TypeError,
  );
});

test("rerankCandidates puts non-finite scores last and supports keep=0", async () => {
  const candidates = [
    { id: "a", text: "alpha" },
    { id: "b", text: "beta" },
    { id: "c", text: "gamma" },
  ];
  const ranked = await rerankCandidates({
    candidates,
    render: (item) => item.text,
    rerank: () => [NaN, 2, -Infinity],
  });
  assert.deepEqual(ranked.map((item) => item.id), ["b", "a", "c"]);

  const none = await rerankCandidates({
    candidates,
    render: (item) => item.text,
    rerank: () => [1, 2, 3],
    keep: 0,
  });
  assert.deepEqual(none, []);
});

test("assemble snaps the best chunk span to a natural paragraph", () => {
  // The focus paragraph is longer than snapToNatural's 400-char minimum, so it
  // is returned whole instead of being grown across neighbouring paragraphs.
  const sentence =
    "Widgets are the focus of this paragraph, and this sentence adds the length needed to keep it on its own.";
  const focus = [sentence, sentence, sentence, sentence, sentence].join(" ");
  const text = "First paragraph is here.\n\n" + focus + "\n\nThird paragraph is elsewhere.";
  const turn = makeTurn(1, text);
  const start = text.indexOf("Widgets");
  const chunks = [makeChunk(1, 1, 0.4, 0, 5), makeChunk(2, 1, 0.9, start, start + 7)];

  const items = assemble({
    ranked: [{ turn_id: 1, score: 0.77 }],
    turnMeta: turnMap([turn]),
    chunks,
    k: 1,
  });

  assert.equal(items.length, 1);
  assert.deepEqual(items[0].span, {
    start: text.indexOf(focus),
    end: text.indexOf(focus) + focus.length,
  });
  assert.equal(items[0].text, focus);
  assert.equal(items[0].truncated, false);
  assert.equal(items[0].turn_id, 1);
  assert.equal(items[0].score, 0.77);
  assert.equal(items[0].harness, "dsh");
  assert.equal(items[0].session_id, "sess-1");
  assert.equal(items[0].project, "proj");
  assert.equal(items[0].ts, turn.ts);
});

test("assemble respects k and keeps the ranked order", () => {
  const turns = [
    makeTurn(1, "First turn only."),
    makeTurn(2, "Second turn only."),
    makeTurn(3, "Third turn only."),
  ];
  const chunks = turns.map((turn) => makeChunk(turn.id, turn.id, 0.5, 0, 5));
  const ranked = [
    { turn_id: 3, score: 0.9 },
    { turn_id: 1, score: 0.8 },
    { turn_id: 2, score: 0.7 },
  ];

  const items = assemble({ ranked, turnMeta: turnMap(turns), chunks, k: 2 });

  assert.deepEqual(items.map((item) => item.turn_id), [3, 1]);
  assert.equal(items[0].text, "Third turn only.");
  assert.deepEqual(
    assemble({ ranked, turnMeta: turnMap(turns), chunks, k: 0 }),
    [],
  );
  assert.equal(assemble({ ranked, turnMeta: turnMap(turns), chunks }).length, 3);
});

test("assemble marks items truncated when maxCharsPerItem forces a cut", () => {
  const text = "x".repeat(500);
  const turn = makeTurn(1, text);

  const items = assemble({
    ranked: [{ turn_id: 1, score: 1, char_start: 200, char_end: 210 }],
    turnMeta: turnMap([turn]),
    k: 1,
    maxCharsPerItem: 100,
  });

  assert.equal(items[0].truncated, true);
  assert.deepEqual(items[0].span, { start: 200, end: 300 });
  assert.equal(items[0].text.length, 100);
});

test("assemble falls back to chunks for provenance", () => {
  const sentence = "Beta paragraph with enough detail to stand on its own as a retrieved memory item.";
  const target = [sentence, sentence, sentence, sentence, sentence].join(" ");
  const text = "Alpha paragraph.\n\n" + target + "\n\nGamma paragraph.";
  const turn = makeTurn(1, text);
  const chunks = [makeChunk(5, 1, 0.42, text.indexOf("Beta"), text.indexOf("Beta") + 4)];

  const items = assemble({
    ranked: [{ turn_id: 1, score: 0.9 }],
    turnMeta: turnMap([turn]),
    chunks,
    k: 1,
  });

  assert.equal(items[0].text, target);
});

test("assemble grows short paragraphs until snapToNatural minChars is met", () => {
  const text = "Alpha one.\n\nBeta two.\n\nGamma three.";
  const turn = makeTurn(1, text);
  const start = text.indexOf("Beta");

  const items = assemble({
    ranked: [{ turn_id: 1, score: 1, char_start: start, char_end: start + 4 }],
    turnMeta: turnMap([turn]),
    k: 1,
  });

  assert.equal(items[0].text, text);
});

test("assemble skips ranked turns without metadata", () => {
  const items = assemble({
    ranked: [
      { turn_id: 99, score: 1 },
      { turn_id: 1, score: 0.5 },
    ],
    turnMeta: turnMap([makeTurn(1, "Single paragraph here.")]),
    k: 2,
  });

  assert.deepEqual(items.map((item) => item.turn_id), [1]);
  assert.equal(items[0].text, "Single paragraph here.");
});

test("retrieval pipeline: scored chunks -> rerank -> assembled evidence", async () => {
  const turnOne = makeTurn(1, "Widgets work by spinning.");
  const turnTwo = makeTurn(2, "Config lives in config.json.");
  const turnThree = makeTurn(3, "Nothing to see here.");
  const turnMeta = turnMap([turnOne, turnTwo, turnThree]);
  const chunks = [
    makeChunk(10, 1, 0.8, turnOne.text.indexOf("spinning"), turnOne.text.indexOf("spinning") + 8),
    makeChunk(11, 2, 0.5, turnTwo.text.indexOf("config.json"), turnTwo.text.indexOf("config.json") + 6),
    makeChunk(12, 3, 0.9, turnThree.text.indexOf("Nothing"), turnThree.text.indexOf("Nothing") + 7),
  ];
  let seen = null;

  const ranked = await rankTurns({
    chunks,
    turnMeta,
    pool: 3,
    query: "widgets",
    rerank: (pairs) => {
      seen = pairs;
      // Pair order is aggregate order: turn 3 (0.9), turn 1 (0.8), turn 2 (0.5).
      return [0.3, 0.2, 0.95];
    },
  });

  assert.deepEqual(seen.map(([, text]) => text), [turnThree.text, turnOne.text, turnTwo.text]);
  assert.deepEqual(ranked.map((entry) => entry.turn_id), [2, 3, 1]);

  const items = assemble({ ranked, turnMeta, chunks, k: 2 });

  assert.deepEqual(items.map((item) => item.turn_id), [2, 3]);
  assert.equal(items[0].text, turnTwo.text);
  assert.equal(items[1].text, turnThree.text);
  assert.equal(items[0].truncated, false);
});
