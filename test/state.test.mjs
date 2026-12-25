import test from "node:test";
import assert from "node:assert/strict";
import { hiddenRanges, injectionState, isHidden, isRewindMarker, lastAssistantTail, recentConversation, userMessagesInRange } from "../lib/session-state.mjs";

const memoryBlock = (seq, turns) => ({ type: "user/message", seq, data: { source: { kind: "memory", form: "recall", turns }, content: [] } });
const userMessage = (seq, id, kind = "user") => ({ type: "user/message", seq, data: { id, source: { kind }, content: [{ type: "text", text: "q" }] } });
const assistant = (seq, text) => ({ type: "assistant/message", seq, data: { message: { content: [{ type: "text", text }] } } });
const replace = (seq, startSeq, endSeq, kind = "dsh-rewind") => ({
  type: "user/message", seq, data: { source: { kind }, content: [{ type: "text", text: "(empty message)" }] },
  sourceEventSeqs: [], surfaceOp: { op: "replace", startSeq, endSeq },
});

test("hiddenRanges reads replace surface ops", () => {
  const log = [replace(10, 2, 5), { type: "user/message", seq: 11, data: { source: { kind: "user" } } }];
  assert.deepEqual(hiddenRanges(log), [[2, 5]]);
  assert.equal(isHidden(3, hiddenRanges(log)), true);
  assert.equal(isHidden(6, hiddenRanges(log)), false);
  assert.equal(isHidden(11, hiddenRanges(log)), false);
});

test("injectionState ignores blocks and ledgers hidden by a replace", () => {
  const log = [
    memoryBlock(2, [100, 101]),
    assistant(3, "old reply"),
    replace(4, 2, 3),
    { type: "tool/ptc-dispatch", seq: 5, data: { name: "memory_search", meta: { turns: [200] } } },
    memoryBlock(6, [300]),
  ];
  const state = injectionState(log);
  assert.equal(state.seeded, true);
  assert.deepEqual([...state.ids].sort((a, b) => a - b), [200, 300]);
});

test("a session whose only memory block was rewound is seeded again", () => {
  const log = [memoryBlock(2, [100]), replace(3, 2, 2, "dsh-rewind")];
  const state = injectionState(log);
  assert.equal(state.seeded, false);
  assert.equal(state.ids.size, 0);
});

test("injectionState still reads the legacy [turn:id] body markers", () => {
  const legacy = { type: "user/message", seq: 2, data: { source: { kind: "memory", form: "snapshot" }, content: [{ type: "text", text: "[turn:7] old" }] } };
  const state = injectionState([legacy]);
  assert.deepEqual([...state.ids], [7]);
});

test("lastAssistantTail skips hidden replies", () => {
  const log = [assistant(2, "old"), replace(3, 2, 2), assistant(4, "new tail")];
  assert.equal(lastAssistantTail(log, 600), "new tail");
  assert.equal(lastAssistantTail([assistant(2, "old"), replace(3, 2, 2)], 600), "");
});

test("rewind marker is recognized only when it replaces a range", () => {
  assert.equal(isRewindMarker(replace(10, 2, 5)), true);
  assert.equal(isRewindMarker({ type: "user/message", seq: 10, data: { source: { kind: "dsh-rewind" } } }), false);
});

test("userMessagesInRange maps hidden seqs to turn keys", () => {
  const log = [
    userMessage(2, "u1"),
    assistant(3, "a"),
    userMessage(4, "ctx", "runtime-context"),
    userMessage(5, "u2"),
    assistant(6, "b"),
    replace(7, 2, 6),
  ];
  assert.deepEqual(userMessagesInRange(log, 2, 6), ["u1", "u2"]);
  assert.deepEqual(userMessagesInRange(log, 5, 5), ["u2"]);
  assert.deepEqual(userMessagesInRange(log, 6, 2), []);
});

test("injectionState records knowledge atom ids from the message envelope", () => {
  const log = [
    { type: "user/message", seq: 2, data: { source: { kind: "memory", form: "recall", turns: [100], knowledge: ["k_a", "k_b"] }, content: [] } },
    memoryBlock(4, [101]),
  ];
  const state = injectionState(log);
  assert.deepEqual([...state.knowledgeIds].sort(), ["k_a", "k_b"]);
  assert.equal(state.seeded, true);
  assert.deepEqual([...state.ids].sort((a, b) => a - b), [100, 101]);
});
test("injectionState counts all human turns for an absolute knowledge cycle", () => {
  const log = [
    { type: "user/message", seq: 1, data: { source: { kind: "user" }, content: [{ type: "text", text: "old" }] } },
    { type: "assistant/message", seq: 2, data: { message: { content: [{ type: "text", text: "reply" }] } } },
    { type: "tool/ptc-dispatch", seq: 3, data: { name: "memory_search", meta: { turns: [9], knowledge: ["k_tool"] } } },
    { type: "user/message", seq: 4, data: { source: { kind: "memory", form: "recall", turns: [10], knowledgeAt: 2, knowledgePending: false }, content: [] } },
    { type: "user/message", seq: 5, data: { source: { kind: "user" }, content: [{ type: "text", text: "new" }] } },
    replace(6, 5, 5),
    { type: "user/message", seq: 7, data: { source: { kind: "user" }, content: [{ type: "text", text: "visible" }] } },
  ];
  const state = injectionState(log);
  assert.equal(state.humanTurns, 3);
  assert.equal(state.knowledgeAt, 2);
  assert.equal(state.knowledgePending, false);
  assert.deepEqual([...state.knowledgeIds].sort(), ["k_tool"]);
});

test("injectionState reports a pending knowledge review on the newest block", () => {
  const log = [
    { type: "user/message", seq: 1, data: { source: { kind: "memory", turns: [1], knowledgeAt: 4 }, content: [] } },
    { type: "user/message", seq: 2, data: { source: { kind: "memory", turns: [2], knowledgePending: true, knowledgePendingSource: "auto", startupPending: true }, content: [] } },
  ];
  const state = injectionState(log);
  assert.equal(state.knowledgeAt, 4);
  assert.equal(state.knowledgePending, true);
  assert.equal(state.knowledgePendingSource, "auto");
  assert.equal(state.startupPending, true);
});

test("recentConversation skips memory blocks, hidden turns and tool text", () => {
  const log = [
    userMessage(1, "u1", "user"),
    assistant(2, "a1"),
    { type: "user/message", seq: 3, data: { source: { kind: "memory" }, content: [{ type: "text", text: "memory block" }] } },
    userMessage(4, "u2", "user"),
    assistant(5, "a2"),
    replace(6, 1, 5),
    userMessage(7, "u3", "user"),
    assistant(8, "a3"),
  ];
  assert.equal(recentConversation(log, { turns: 2 }), "user: q\nassistant: a3");
  assert.equal(recentConversation([userMessage(1, "u1", "user"), assistant(2, "a1"), userMessage(3, "u2", "user"), assistant(4, "a2")], { turns: 1 }), "user: q\nassistant: a2");
});

test("recentConversation keeps the tail when the context is capped", () => {
  const log = [userMessage(1, "u1", "user"), assistant(2, "a".repeat(500))];
  const text = recentConversation(log, { turns: 1, maxChars: 50 });
  assert.equal(text.length, 50);
  assert.equal(text, "a".repeat(50));
});
