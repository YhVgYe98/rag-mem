import test from "node:test";
import assert from "node:assert/strict";
import { isLowInformationTurn, isLowSignalQuery, isPromptEcho } from "../lib/retrieval.mjs";

test("isLowSignalQuery flags continuation prompts", () => {
  for (const query of ["继续", "继续。", "继续吧", "ok", "OK!", "好的", "嗯", "行", "go on"]) {
    assert.equal(isLowSignalQuery(query), true, query);
  }
  assert.equal(isLowSignalQuery(""), true);
  assert.equal(isLowSignalQuery("嗯嗯嗯嗯嗯"), true);
});

test("isLowSignalQuery keeps real questions", () => {
  for (const query of ["怎么解析 dsh 的 zstd 会话文件", "fip.bin", "为什么 0x248 不行", "好的，把 mars5 那段也改一下"]) {
    assert.equal(isLowSignalQuery(query), false, query);
  }
});

test("isLowInformationTurn drops a prompt with no reply", () => {
  assert.equal(isLowInformationTurn({ userChars: 2, asstChars: 0 }), true);
  assert.equal(isLowInformationTurn({ userChars: 30, asstChars: 15 }), true);
});

test("isLowInformationTurn keeps short prompts that earned a real answer", () => {
  assert.equal(isLowInformationTurn({ userChars: 2, asstChars: 1786 }), false);
  assert.equal(isLowInformationTurn({ userChars: 120, asstChars: 40 }), false);
  assert.equal(isLowInformationTurn(null), true);
});

test("isPromptEcho only fires when the passage is the prompt itself", () => {
  assert.equal(isPromptEcho("继续", "继续"), true);
  assert.equal(isPromptEcho("继续\n\n继续吧", "继续"), true);
  assert.equal(isPromptEcho("继续\n\n" + "真正的回答内容".repeat(50), "继续"), false);
  assert.equal(isPromptEcho("完全不同的历史记录", "继续"), false);
  assert.equal(isPromptEcho("", "继续"), false);
});
