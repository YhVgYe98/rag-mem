#!/usr/bin/env node
// End-to-end self test: capture -> chunk -> embed -> inject -> tool, all in a
// throwaway directory. It is the only check that exercises the real models and
// the real plugin wiring together.
//
//   node scripts/selftest.mjs
//
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { EMBED_DIR, RERANK_DIR } from "./model-paths.mjs";

const HERE = path.dirname(new URL(import.meta.url).pathname);
const LIB = pathToFileURL(path.join(HERE, "..", "lib")).href;

const { apply } = await import(LIB + "/index.js");
const { Embedder, Reranker, SharedTokenizer, memSnapshot } = await import(LIB + "/engine.mjs");
const { chunkPendingTurns, embedPendingChunks } = await import(LIB + "/indexer.mjs");
const { loadIndex, openStore } = await import(LIB + "/store.mjs");

// EMBED_DIR / RERANK_DIR come from model-paths.mjs, with EMBED_DIR/RERANK_DIR env overrides.
const THREADS = Number(process.env.THREADS ?? 3);
const DIR = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-memory-selftest-"));
const STORE = path.join(DIR, "store");

function makeCtx() {
  const registered = new Map();
  const handlers = new Map();
  const warnings = [];
  const disposers = [];
  const ctx = { registered, handlers, warnings, disposers, logger: { info() {}, warn: (m) => { warnings.push(String(m)); console.error("warn: " + m); } } };
  ctx.tools = { register: (tool) => registered.set(tool.name, tool) };
  ctx.on = (name, cb) => { handlers.set(name, cb); return () => handlers.delete(name); };
  // cordis effect semantics: run the callback now, keep the disposer it returns,
  // and run disposers in reverse order on unload. Reproducing that here keeps the
  // selftest honest about apply()'s lifecycle; without it apply() throws late and
  // the plugin is silently "disabled" while the assertions still pass.
  ctx.effect = (callback, label) => {
    const dispose = callback();
    if (typeof dispose === "function") disposers.push({ label: label ?? "", dispose });
    return () => {};
  };
  ctx.dispose = async () => {
    while (disposers.length > 0) {
      const item = disposers.pop();
      await item.dispose();
    }
  };
  return ctx;
}

const CORPUS = [
  ["dsh 的会话是 zstd 压缩的 jsonl，每行一个事件，要用 zlib.zstdDecompressSync 解压", "对，Node 26 内置 zstd，先解压成文本再逐行 JSON.parse。"],
  ["eMMC HS200 在 mars5 上过不了，PHY 寄存器 CVI_SDHCI_PHY_DLY_STS 设成 0x248 就失败", "改回 0x244，并确认 ds delay 有效区间，不要照抄 mars3 的偏移。"],
  ["Confluence 上传 md 时先用 pandoc 转页面，图片当单独附件", "代码块转代码宏，mermaid 先转 SVG 再作为图片附件上传。"],
  // no assistant reply: the prompt echoed back, not evidence
  ["继续", ""],
];

function assert(ok, message) {
  if (!ok) {
    console.error("FAIL: " + message);
    process.exit(1);
  }
  console.log("ok: " + message);
}

// 1. capture through the plugin's own session/event path
{
  const ctx = makeCtx();
  await apply(ctx, { storageDir: STORE, embedDir: path.join(DIR, "no-embedder"), rerankDir: path.join(DIR, "no-reranker"), threads: THREADS });
  const session = { id: "selftest", header: { cwd: "/home/yang-work" } };
  const emit = (type, data, time) => ctx.handlers.get("session/event")(session, { type, seq: 1, time, data });
  let t = Date.now();
  CORPUS.forEach(([question, answer], turn) => {
    emit("turn/start", { turn }, (t += 1000));
    emit("user/message", { id: "u" + turn, role: "user", content: [{ type: "text", text: question }], source: { kind: "user" } }, (t += 1));
    emit("assistant/message", { message: { role: "assistant", content: [{ type: "text", text: answer }], source: { kind: "model" } } }, (t += 1));
    emit("turn/end", { turn }, (t += 1));
  });
  assert(ctx.handlers.has("agent/pre-step"), "pre-step injection registered");
  assert(ctx.registered.has("memory_search"), "memory_search registered");
  assert(ctx.registered.has("memory_forget"), "memory_forget registered");
  assert(ctx.disposers.length > 0, "plugin registered a cleanup effect");
  assert(!ctx.warnings.some((w) => w.includes("memory disabled")), "plugin stayed enabled");
  await ctx.dispose();
  await ctx.dispose();
}

// 2. build the derivative index off the captured rows
{
  const store = openStore(path.join(STORE, "memory.db"));
  const tokenizer = new SharedTokenizer(path.join(EMBED_DIR, "tokenizer.json"));
  const embedder = new Embedder({ modelDir: EMBED_DIR, pooling: "mean", maxTokens: 256, batchSize: 8, threads: THREADS, tokenizer });
  await embedder.load();
  const dim = 384;
  const chunks = await chunkPendingTurns({ store, tokenizer: tokenizer.get() });
  assert(chunks > 0, "chunked " + chunks + " windows");
  assert(store.prepare("SELECT COUNT(*) AS n FROM turn WHERE state = 'skipped'").get().n === 1, "a turn made only of short windows is skipped at index time");
  const res = await embedPendingChunks({ store, embedder, vecPath: path.join(STORE, "vectors-hs-embed-1-onnx.f32"), embedVer: "hs-embed-1-onnx", dim });
  assert(res.done === chunks, "embedded every window");
  assert(loadIndex(store).length === chunks, "index joins chunks to turns");
  embedder.release();
  store.close();
}

// 3. the real thing: inject + tool, with both models loaded
{
  const ctx = makeCtx();
  // minScore 0: the fixture corpus is three turns, so calibrated thresholds do
  // not apply; the gate itself is exercised by unit tests.
  await apply(ctx, { storageDir: STORE, embedDir: EMBED_DIR, rerankDir: RERANK_DIR, threads: THREADS, minScore: 0 });
  const userMessage = { id: "m1", role: "user", content: [{ type: "text", text: "我们之前怎么解析 dsh 的 zstd 会话文件？" }], source: { kind: "user" } };
  // Plugin state lives in the session log, so the fixture is a session whose log
  // starts empty.
  const session = { id: "live", log: [] };
  const started = performance.now();
  const decision = await ctx.handlers.get("agent/pre-step")(
    { agent: { session }, messages: [userMessage], step: 1, signal: new AbortController().signal },
    async () => ({ messages: [userMessage] }),
  );
  const elapsedMs = performance.now() - started;
  const blocks = decision.messages.filter((m) => m.source?.kind === "memory");
  const text = blocks.flatMap((m) => m.content.map((b) => b.text)).join("\n");
  assert(blocks.length === 0 || text.includes("[memory]"), "injection carries the [memory] header");
  assert(text.includes("zstd"), "injection found the zstd turn (first request after model warmup)");
  const injectedIds = blocks.flatMap((m) => m.source?.turns ?? []);
  assert(injectedIds.length > 0, "injection records the turn ids it used in the message source");
  assert(!/\[turn:\d+\]/.test(text), "the injected text carries no internal ids");

  // A second request in the same session carries the first block in context: the
  // ids already injected must not come back, and the block must not be re-seeded.
  const memoryMessages = decision.messages.filter((m) => m.source?.kind === "memory");
  const firstIds = new Set(injectedIds.map(String));
  // the first injection is now part of the durable session log
  const afterSeed = { id: "live", log: memoryMessages.map((message) => ({ type: "user/message", data: message })) };
  const decision2 = await ctx.handlers.get("agent/pre-step")(
    { agent: { session: afterSeed }, messages: [userMessage], step: 1, signal: new AbortController().signal },
    async () => ({ messages: [userMessage] }),
  );
  // Only blocks appended by this call are new; the ones handed in through the
  // request are already part of the context.
  const appended = decision2.messages.filter((m) => m.source?.kind === "memory" && !memoryMessages.includes(m));
  const appendedIds = new Set(appended.flatMap((m) => m.source?.turns ?? []).map(String));
  const repeated = [...appendedIds].filter((id) => firstIds.has(id));
  assert(repeated.length === 0, "second request repeats no injected turn (got " + repeated.join(",") + ")");
  assert(appended.length === 0 || appendedIds.size > 0, "any new block carries new turn ids");

  const tool = ctx.registered.get("memory_search");

  // a passage that is only the prompt itself must not come back
  const echo = await tool.execute({ query: "继续", k: 3 });
  assert(echo.items.every((it) => it.text.trim() !== "继续"), "recall drops prompt-echo passages");

  // ... and a continuation-only prompt skips the automatic channel entirely
  const continuation = { id: "m9", role: "user", content: [{ type: "text", text: "继续" }], source: { kind: "user" } };
  const continuationDecision = await ctx.handlers.get("agent/pre-step")(
    { agent: { session: { id: "continuation" } }, messages: [continuation], step: 1, signal: new AbortController().signal },
    async () => ({ messages: [continuation] }),
  );
  assert(continuationDecision.messages.filter((m) => m.source?.kind === "memory").length === 0, "auto recall skips a continuation-only prompt");

  const result = await tool.execute({ query: "eMMC HS200 寄存器", k: 2 });
  assert(result.items.length > 0, "tool returned " + result.items.length + " item(s)");
  assert(result.items[0].text.includes("HS200"), "tool ranked the eMMC turn first");

  assert(typeof result.items[0].turn_id === "number", "tool output keeps turn ids in the structured result");
  assert(!/\[turn:\d+\]/.test(result.items.map((it) => it.text).join("")), "tool text carries no internal ids");

  // The manual tool's results are not repeated by the automatic channel. The ids
  // travel as tool-private metadata (presentationMeta), which the harness
  // persists on the dispatch event -- so this survives restarts.
  const servedId = result.items[0].turn_id;
  const toolMeta = tool.output.presentationMeta({ query: "x" }, result);
  assert(Array.isArray(toolMeta.turns) && toolMeta.turns.includes(servedId), "tool output declares durable turn metadata");
  const toolSession = { id: "tool-dedup", log: [{ type: "tool/ptc-dispatch", data: { name: "memory_search", meta: toolMeta } }] };
  const followUp = { id: "m10", role: "user", content: [{ type: "text", text: "eMMC HS200 寄存器" }], source: { kind: "user" } };
  const afterTool = await ctx.handlers.get("agent/pre-step")(
    { agent: { session: toolSession }, messages: [followUp], step: 1, signal: new AbortController().signal },
    async () => ({ messages: [followUp] }),
  );
  const afterToolIds = afterTool.messages.filter((m) => m.source?.kind === "memory").flatMap((m) => m.source?.turns ?? []);
  assert(!afterToolIds.includes(servedId), "auto recall does not repeat a passage the tool already served");
  assert(!ctx.warnings.some((w) => w.includes("memory disabled")), "plugin stayed enabled");
  await ctx.dispose();
  await ctx.dispose();
  console.log("inject " + elapsedMs.toFixed(0) + " ms (cold, includes model load), mem " + JSON.stringify(memSnapshot()));
}

console.log("selftest passed; fixtures left in " + DIR);
