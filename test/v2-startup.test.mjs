import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Config, normalizeConfig } from "../lib/config.mjs";
import { startV2 } from "../lib/v2/plugin.mjs";

test("startV2 registers tools, core section and capture hooks without model files", async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-start-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const tools = [];
  const sections = [];
  const listeners = [];
  const effects = [];
  const warnings = [];
  const ctx = {
    logger: { warn: (message) => warnings.push(message), info: () => {} },
    llm: {},
    tools: { register: (tool) => tools.push(tool) },
    systemPrompt: { section: (section) => sections.push(section), getSectionOrder: () => 3100 },
    on: (name, handler) => listeners.push({ name, handler }),
    effect: (fn) => effects.push(fn()),
  };
  const cfg = normalizeConfig(Config({
    designVersion: 2,
    storageDir: dir,
    modelsDir: dir,
    embedDir: path.join(dir, "missing-embed"),
    rerankDir: path.join(dir, "missing-rerank"),
    distillEnabled: true,
    autoInject: true,
    core: { maxItems: 0 },
    inject: { l1MaxItems: 8, l0MaxItems: 8 },
  }));
  await startV2(ctx, cfg);
  assert.ok(warnings.some((warning) => /distillProvider and distillModel/.test(warning)));
  assert.deepEqual(tools.map((tool) => tool.name).sort(), ["memory_forget", "memory_search"]);
  assert.equal(sections.length, 1);
  assert.equal(sections[0].name, "memory:core");
  assert.ok(listeners.some((entry) => entry.name === "session/event"));
  assert.ok(listeners.some((entry) => entry.name === "agent/pre-step"));
  assert.equal(effects.length, 1);
  assert.equal(typeof effects[0], "function");
  await effects[0]();
  assert.equal(fs.existsSync(path.join(dir, "memory.db-wal")), false);
});
