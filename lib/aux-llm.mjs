import { BlockAssembler, createUserMessage } from "@deepseek-ai/dsh-llm";

/**
 * One auxiliary text generation on a fresh message list. The caller supplies the
 * route (provider/model/reasoningEffort); the plugin owns timeout, abort merging,
 * source tagging, and stream assembly. No message is appended to the main session.
 */
export async function callLlmText({
  llm,
  route,
  system,
  prompt,
  maxTokens,
  timeoutMs = 30000,
  signal = null,
  sessionId = null,
  sourceKind = "rag-mem-aux",
  timeoutMessage = "auxiliary model timeout",
  abortedMessage = "auxiliary model call aborted",
} = {}) {
  if (!llm || typeof llm.prepareCall !== "function") throw new Error("llm service unavailable");
  if (!route || !route.provider || !route.model) throw new Error("auxiliary model route unavailable");
  const timeout = new AbortController();
  const timer = setTimeout(() => timeout.abort(new Error(timeoutMessage)), Math.max(1000, Number(timeoutMs) || 30000));
  timer.unref?.();
  const callSignal = signal ? AbortSignal.any([signal, timeout.signal]) : timeout.signal;
  try {
    if (callSignal.aborted) throw new Error(abortedMessage);
    const call = await llm.prepareCall(
      {
        provider: route.provider,
        model: route.model,
        maxTokens,
        ...(route.reasoningEffort ? { reasoningEffort: route.reasoningEffort } : {}),
      },
      callSignal,
      (controls) => controls,
    );
    const options = {
      ...call.config,
      system,
      sessionId,
      signal: callSignal,
      messages: [createUserMessage({ content: [{ type: "text", text: prompt }], source: { kind: sourceKind } })],
    };
    const assembler = new BlockAssembler();
    for await (const chunk of call.stream(options)) assembler.push(chunk);
    // The dsh runtime reports adapter, dispatch and iteration failures as a
    // terminal finish chunk instead of throwing. Treating an empty text body as
    // success would make a failed extraction look like "no facts" and advance
    // the distillation cursor past evidence that was never read.
    const finish = assembler.finish;
    if (finish?.kind === "error" || finish?.kind === "aborted") {
      const detail = finish.failure?.message;
      const message = timeout.signal.aborted
        ? timeoutMessage
        : signal?.aborted
          ? abortedMessage
          : detail || (finish.kind === "aborted" ? abortedMessage : "auxiliary model failed");
      throw new Error(message);
    }
    if (finish?.kind === "max-tokens") {
      const err = new Error("auxiliary model response truncated at maxTokens");
      // Distillation treats a truncated answer as deterministic: retrying the
      // same prompt/budget cannot succeed, so it consumes the window instead of
      // leaving the cursor stuck forever.
      err.code = "AUX_MAX_TOKENS";
      throw err;
    }
    const text = assembler
      .blocks()
      .filter((block) => block && block.type === "text")
      .map((block) => block.text)
      .join("\n")
      .trim();
    return { text, model: route.model };
  } finally {
    clearTimeout(timer);
  }
}
