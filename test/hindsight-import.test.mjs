import test from "node:test";
import assert from "node:assert/strict";
import {
  messagesToTurns,
  pageType,
  parseConversationDocument,
  parseDshDocument,
  parseHermesDocument,
  splitKnowledgeContent,
} from "../lib/hindsight-import.mjs";

test("splitKnowledgeContent flattens markdown and respects the character cap", () => {
  const page = [
    "## Scope: which projects are recorded",
    "This bank is shared by several projects. Memory records six project families.",
    "- **Decision:** dsh-memory uses SQLite for the raw history. It is append-only.",
    "1. Convention: every mutation leaves an audit row.",
    "| column | meaning |",
    "|---|---|",
    "~~~",
    "const hidden = true;",
    "~~~",
    "x",
    "Long sentence " + "a".repeat(140) + ".",
  ].join("\n");
  const atoms = splitKnowledgeContent(page, { maxChars: 100, minChars: 8 });
  assert.ok(atoms.length >= 3);
  for (const atom of atoms) {
    assert.ok(Array.from(atom.replace(/\s+/g, "")).length <= 100, "atom over cap: " + atom);
    assert.ok(!atom.includes("|"));
    assert.ok(!atom.includes("hidden"));
  }
  assert.ok(atoms.some((atom) => atom.includes("SQLite")));
  assert.ok(atoms.some((atom) => atom.includes("audit")));
});

test("splitKnowledgeContent merges short sentences up to the cap", () => {
  const atoms = splitKnowledgeContent("短句一。短句二。短句三。", { maxChars: 100, minChars: 2 });
  assert.deepEqual(atoms, ["短句一。短句二。短句三。"]);
});

test("pageType maps page names onto knowledge types", () => {
  assert.equal(pageType("Key decisions and rationale"), "decision");
  assert.equal(pageType("Initiatives and enhancements"), "decision");
  assert.equal(pageType("Conventions and patterns"), "procedure");
  assert.equal(pageType("Component map"), "fact");
  assert.equal(pageType("Core concepts"), "fact");
});

test("parseDshDocument pairs user messages with the following assistant text", () => {
  const text = [
    JSON.stringify({ role: "system", content: "REF-ID: x", timestamp: "2026-11-18T10:00:00Z" }),
    JSON.stringify({ role: "user", content: "第一个问题", timestamp: "2026-11-18T10:00:01Z" }),
    JSON.stringify({ role: "action", content: "run_code", timestamp: "2026-11-18T10:00:02Z" }),
    JSON.stringify({ role: "assistant", content: "第一个回答", timestamp: "2026-11-18T10:00:03Z" }),
    JSON.stringify({ role: "user", content: "第二个问题", timestamp: "2026-11-18T10:01:00Z" }),
    JSON.stringify({ role: "assistant", content: "第二个回答", timestamp: "2026-11-18T10:01:02Z" }),
  ].join("\n");
  const parsed = parseDshDocument(text);
  assert.equal(parsed.kind, "dsh");
  assert.deepEqual(parsed.turns.map((turn) => turn.user), ["第一个问题", "第二个问题"]);
  assert.deepEqual(parsed.turns.map((turn) => turn.asst), ["第一个回答", "第二个回答"]);
  assert.equal(parsed.turns[0].ts, Date.parse("2026-11-18T10:00:01Z"));
  assert.equal(parseDshDocument("记录时间 2026-11-16\n\n用户报告：..."), null);
});

test("parseHermesDocument reads line-wise message arrays and strips role prefixes", () => {
  const line1 = JSON.stringify([[{ role: "user", content: "User: 第一问", timestamp: "2026-11-09T01:30:58+08:00" }, { role: "assistant", content: "Assistant: 第一答", timestamp: "2026-11-09T01:31:00+08:00" }]]);
  const line2 = JSON.stringify([[{ role: "user", content: "User: 第二问", timestamp: "2026-11-09T01:33:00+08:00" }, { role: "assistant", content: "Assistant: 第二答", timestamp: "2026-11-09T01:33:30+08:00" }]]);
  const parsed = parseHermesDocument(line1 + "\n" + line2);
  assert.equal(parsed.kind, "hermes");
  assert.deepEqual(parsed.turns.map((turn) => turn.user), ["第一问", "第二问"]);
  assert.deepEqual(parsed.turns.map((turn) => turn.asst), ["第一答", "第二答"]);
  assert.equal(parseHermesDocument("plain notes with no JSON"), null);
});

test("parseConversationDocument tries both formats and skips notes", () => {
  const dsh = parseConversationDocument(JSON.stringify({ role: "user", content: "q", timestamp: "2026-11-18T10:00:00Z" }) + "\n" + JSON.stringify({ role: "assistant", content: "a", timestamp: "2026-11-18T10:00:01Z" }));
  assert.equal(dsh.kind, "dsh");
  assert.equal(parseConversationDocument("hermes-builtin memory note, no JSON"), null);
});

test("messagesToTurns keeps assistant messages without a user opener out of turns", () => {
  const turns = messagesToTurns([
    { role: "assistant", content: "orphan" },
    { role: "user", content: "q", timestamp: "2026-11-18T10:00:00Z" },
    { role: "assistant", content: "a1" },
    { role: "assistant", content: "a2" },
  ]);
  assert.equal(turns.length, 1);
  assert.equal(turns[0].asst, "a1\n\na2");
});
