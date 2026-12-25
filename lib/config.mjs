import os from "node:os";
import path from "node:path";
import z from "@deepseek-ai/schemastery";

// Public configuration is grouped by top-level memory API:
// seed injection, cycle injection, distillation, and maintenance.
// normalizeConfig() keeps the existing flat runtime shape for lib modules
// while the public profile uses the grouped interface.

const FLAT_DEFAULTS = {
  modelsDir: path.join(os.homedir(), ".cache/rag-mem/models"),
  embedModel: "hindsight-ai/hs-embed-1",
  embedRevision: "3164caa4db95a03faac8a327f914f7c8f42d2f98",
  rerankModel: "hindsight-ai/hs-rerank-1",
  rerankRevision: "927f5be31280298a51cf29af8a29cb111ed812c5",
  embedDir: "",
  rerankDir: "",
  storageDir: path.join(os.homedir(), ".dsh/storages/memory"),
  threads: 3,
  seedK: 5,
  perTurnK: 5,
  perTurnEveryTurns: 1,
  pool: 20,
  maxCharsPerItem: 2000,
  rerankMaxChars: 1000,
  rerankQueryMaxTokens: 96,
  injectMaxChars: 4000,
  minScore: 1,
  autoInject: true,
  rawAutoInject: true,
  redact: true,
  captureSubagents: false,
  injectSubagents: false,
  cpuMemArena: true,
  minChunkChars: 8,
  anchorQuery: true,
  anchorMaxChars: 600,
  anchorBelowChars: 8,
  distillEnabled: true,
  distillEveryTurns: 5,
  distillWindowTurns: 5,
  distillMaxFacts: 3,
  distillMaxChars: 160,
  distillNeighbors: 5,
  distillRetries: 2,
  distillExtractMaxTokens: 700,
  distillDecideMaxTokens: 800,
  distillTimeoutMs: 120000,
  distillProvider: "",
  distillModel: "",
  distillReasoningEffort: "",
  knowledgeAutoInject: true,
  knowledgeSeedK: 5,
  knowledgeK: 5,
  knowledgeMinScore: 0,
  knowledgeRerank: true,
  startBlockK: 5,
  likeHalfLifeDays: 30,
  knowledgeEveryTurns: 2,
  reviewReasoningEffort: "low",
  reviewTimeoutMs: 8000,
  reviewContextTurns: 2,
  designVersion: 1,
  distillWindowMaxTurns: 12,
  distillWindowMaxChars: 12000,
  distillWindowMaxCharsPerTurn: 6000,
  distillIdleFlushMs: 45000,
  distillMaxTokens: 2000,
  maintenanceEveryDistills: 4,
  maintenanceEveryHours: 24,
  maintenanceMaxCandidates: 20,
  maintenanceMaxChanges: 10,
  maintenanceNeighborK: 5,
  coreMaxItems: 24,
  coreAdmission: "llm-review",
  coreCandidateItems: 30,
  coreMaxChanges: 3,
  coreMaxTokens: 1200,
  coreTimeoutMs: 120000,
  injectAdmission: "all",
  injectL1Candidates: 20,
  injectL1MaxItems: 8,
  injectL1MinScore: 0,
  injectL0Candidates: 20,
  injectL0MaxItems: 8,
  injectL0MinScore: 0,
  injectL0MaxCharsPerItem: 2000,
  injectEveryTurns: 1,
  pipelineLeaseMs: 600000,
  pipelineStartupMaxSessions: 20,
  pipelineMaxAttempts: 3,
  pipelineRetryBackoffMs: 30000,
};

export const DEFAULTS = {
  designVersion: 1,
  seed: {
    enabled: true,
    startupK: FLAT_DEFAULTS.startBlockK,
    rawK: FLAT_DEFAULTS.seedK,
    knowledgeK: FLAT_DEFAULTS.knowledgeSeedK,
  },
  cycle: {
    enabled: true,
    injectSubagents: FLAT_DEFAULTS.injectSubagents,
    maxChars: FLAT_DEFAULTS.injectMaxChars,
    raw: {
      enabled: true,
      everyTurns: FLAT_DEFAULTS.perTurnEveryTurns,
      k: FLAT_DEFAULTS.perTurnK,
      minScore: FLAT_DEFAULTS.minScore,
      pool: FLAT_DEFAULTS.pool,
      maxCharsPerItem: FLAT_DEFAULTS.maxCharsPerItem,
      rerankMaxChars: FLAT_DEFAULTS.rerankMaxChars,
      rerankQueryMaxTokens: FLAT_DEFAULTS.rerankQueryMaxTokens,
      anchorQuery: FLAT_DEFAULTS.anchorQuery,
      anchorMaxChars: FLAT_DEFAULTS.anchorMaxChars,
      anchorBelowChars: FLAT_DEFAULTS.anchorBelowChars,
    },
    knowledge: {
      enabled: true,
      everyTurns: FLAT_DEFAULTS.knowledgeEveryTurns,
      k: FLAT_DEFAULTS.knowledgeK,
      minScore: FLAT_DEFAULTS.knowledgeMinScore,
      rerank: FLAT_DEFAULTS.knowledgeRerank,
      review: {
        reasoningEffort: FLAT_DEFAULTS.reviewReasoningEffort,
        timeoutMs: FLAT_DEFAULTS.reviewTimeoutMs,
        contextTurns: FLAT_DEFAULTS.reviewContextTurns,
      },
    },
  },
  distill: {
    enabled: FLAT_DEFAULTS.distillEnabled,
    everyTurns: FLAT_DEFAULTS.distillEveryTurns,
    windowTurns: FLAT_DEFAULTS.distillWindowTurns,
    windowMaxTurns: FLAT_DEFAULTS.distillWindowMaxTurns,
    windowMaxChars: FLAT_DEFAULTS.distillWindowMaxChars,
    windowMaxCharsPerTurn: FLAT_DEFAULTS.distillWindowMaxCharsPerTurn,
    maxFacts: FLAT_DEFAULTS.distillMaxFacts,
    maxChars: FLAT_DEFAULTS.distillMaxChars,
    neighbors: FLAT_DEFAULTS.distillNeighbors,
    retries: FLAT_DEFAULTS.distillRetries,
    extractMaxTokens: FLAT_DEFAULTS.distillExtractMaxTokens,
    decideMaxTokens: FLAT_DEFAULTS.distillDecideMaxTokens,
    maxTokens: FLAT_DEFAULTS.distillMaxTokens,
    idleFlushMs: FLAT_DEFAULTS.distillIdleFlushMs,
    timeoutMs: FLAT_DEFAULTS.distillTimeoutMs,
    provider: FLAT_DEFAULTS.distillProvider,
    model: FLAT_DEFAULTS.distillModel,
    reasoningEffort: FLAT_DEFAULTS.distillReasoningEffort,
  },
  core: {
    maxItems: FLAT_DEFAULTS.coreMaxItems,
    admission: FLAT_DEFAULTS.coreAdmission,
    candidateItems: FLAT_DEFAULTS.coreCandidateItems,
    maxChanges: FLAT_DEFAULTS.coreMaxChanges,
    maxTokens: FLAT_DEFAULTS.coreMaxTokens,
    timeoutMs: FLAT_DEFAULTS.coreTimeoutMs,
  },
  inject: {
    admission: FLAT_DEFAULTS.injectAdmission,
    l1Candidates: FLAT_DEFAULTS.injectL1Candidates,
    l1MaxItems: FLAT_DEFAULTS.injectL1MaxItems,
    l1MinScore: FLAT_DEFAULTS.injectL1MinScore,
    l0Candidates: FLAT_DEFAULTS.injectL0Candidates,
    l0MaxItems: FLAT_DEFAULTS.injectL0MaxItems,
    l0MinScore: FLAT_DEFAULTS.injectL0MinScore,
    l0MaxCharsPerItem: FLAT_DEFAULTS.injectL0MaxCharsPerItem,
    everyTurns: FLAT_DEFAULTS.injectEveryTurns,
  },
  pipeline: {
    leaseMs: FLAT_DEFAULTS.pipelineLeaseMs,
    startupMaxSessions: FLAT_DEFAULTS.pipelineStartupMaxSessions,
    maxAttempts: FLAT_DEFAULTS.pipelineMaxAttempts,
    retryBackoffMs: FLAT_DEFAULTS.pipelineRetryBackoffMs,
  },
  maintenance: {
    everyDistills: FLAT_DEFAULTS.maintenanceEveryDistills,
    everyHours: FLAT_DEFAULTS.maintenanceEveryHours,
    maxCandidates: FLAT_DEFAULTS.maintenanceMaxCandidates,
    maxChanges: FLAT_DEFAULTS.maintenanceMaxChanges,
    neighborK: FLAT_DEFAULTS.maintenanceNeighborK,
    timeoutMs: 120000,
    maxTokens: 2000,
    capture: {
      subagents: FLAT_DEFAULTS.captureSubagents,
      redact: FLAT_DEFAULTS.redact,
    },
    index: {
      modelsDir: FLAT_DEFAULTS.modelsDir,
      embedModel: FLAT_DEFAULTS.embedModel,
      embedRevision: FLAT_DEFAULTS.embedRevision,
      rerankModel: FLAT_DEFAULTS.rerankModel,
      rerankRevision: FLAT_DEFAULTS.rerankRevision,
      embedDir: FLAT_DEFAULTS.embedDir,
      rerankDir: FLAT_DEFAULTS.rerankDir,
      storageDir: FLAT_DEFAULTS.storageDir,
      threads: FLAT_DEFAULTS.threads,
      minChunkChars: FLAT_DEFAULTS.minChunkChars,
      cpuMemArena: FLAT_DEFAULTS.cpuMemArena,
    },
    feedback: {
      likeHalfLifeDays: FLAT_DEFAULTS.likeHalfLifeDays,
    },
  },
};

const seedSchema = z.object({
  enabled: z.boolean().default(DEFAULTS.seed.enabled).description("Top-level automatic-injection switch; false disables both the one-time seed and all cycle channels."),
  startupK: z.number().default(DEFAULTS.seed.startupK).description("Atoms in the startup block; not reviewed or charged to cycle.maxChars."),
  rawK: z.number().default(DEFAULTS.seed.rawK).description("Raw passages on the seed turn."),
  knowledgeK: z.number().default(DEFAULTS.seed.knowledgeK).description("Reviewed atoms on the seed turn."),
});

const reviewSchema = z.object({
  reasoningEffort: z.string().default(DEFAULTS.cycle.knowledge.review.reasoningEffort).description("Reasoning effort for the auxiliary knowledge reviewer; empty uses the route default."),
  timeoutMs: z.number().default(DEFAULTS.cycle.knowledge.review.timeoutMs).description("One review call timeout; a failure drops only this round's knowledge."),
  contextTurns: z.number().default(DEFAULTS.cycle.knowledge.review.contextTurns).description("Recent turns passed to the reviewer as context."),
});

const cycleSchema = z.object({
  enabled: z.boolean().default(DEFAULTS.cycle.enabled).description("Enable automatic injection after the seed turn."),
  injectSubagents: z.boolean().default(DEFAULTS.cycle.injectSubagents).description("Inject into subagent sessions."),
  maxChars: z.number().default(DEFAULTS.cycle.maxChars).description("Character budget for raw + knowledge; the startup block is outside it."),
  raw: z.object({
    enabled: z.boolean().default(DEFAULTS.cycle.raw.enabled).description("Enable the recurring raw-passage channel; seed.rawK stays active."),
    everyTurns: z.number().default(DEFAULTS.cycle.raw.everyTurns).description("Human turns between raw-passage injections."),
    k: z.number().default(DEFAULTS.cycle.raw.k).description("Raw passages per injection."),
    minScore: z.number().default(DEFAULTS.cycle.raw.minScore).description("Minimum rerank score for raw passages."),
    pool: z.number().default(DEFAULTS.cycle.raw.pool).description("Distinct turns passed to the cross-encoder."),
    maxCharsPerItem: z.number().default(DEFAULTS.cycle.raw.maxCharsPerItem).description("Characters kept per raw passage."),
    rerankMaxChars: z.number().default(DEFAULTS.cycle.raw.rerankMaxChars).description("Turn text characters passed to the reranker."),
    rerankQueryMaxTokens: z.number().default(DEFAULTS.cycle.raw.rerankQueryMaxTokens).description("Token budget for the query side of a rerank pair."),
    anchorQuery: z.boolean().default(DEFAULTS.cycle.raw.anchorQuery).description("Prepend the previous assistant tail for very short prompts."),
    anchorMaxChars: z.number().default(DEFAULTS.cycle.raw.anchorMaxChars).description("Characters of the assistant tail used as the anchor."),
    anchorBelowChars: z.number().default(DEFAULTS.cycle.raw.anchorBelowChars).description("Anchor only below this prompt length."),
  }).default({}),
  knowledge: z.object({
    enabled: z.boolean().default(DEFAULTS.cycle.knowledge.enabled).description("Enable periodic reviewed knowledge injection; seed knowledge and the startup block stay under seed.*."),
    everyTurns: z.number().default(DEFAULTS.cycle.knowledge.everyTurns).description("Human turns between knowledge refreshes."),
    k: z.number().default(DEFAULTS.cycle.knowledge.k).description("Reviewed knowledge atoms per refresh."),
    minScore: z.number().default(DEFAULTS.cycle.knowledge.minScore).description("Cosine prefilter before review; 0 lets every candidate through."),
    rerank: z.boolean().default(DEFAULTS.cycle.knowledge.rerank).description("Rerank the knowledge candidate pool."),
    review: reviewSchema.default({}),
  }).default({}),
}).default({});

const distillSchema = z.object({
  enabled: z.boolean().default(DEFAULTS.distill.enabled).description("Enable background distillation."),
  everyTurns: z.number().default(DEFAULTS.distill.everyTurns).description("Completed turns between distillation runs."),
  windowTurns: z.number().default(DEFAULTS.distill.windowTurns).description("Legacy alias for windowMaxTurns."),
  windowMaxTurns: z.number().default(DEFAULTS.distill.windowMaxTurns).description("V2 oldest undistilled turns read per run."),
  windowMaxChars: z.number().default(DEFAULTS.distill.windowMaxChars).description("V2 prompt character cap for the whole window."),
  windowMaxCharsPerTurn: z.number().default(DEFAULTS.distill.windowMaxCharsPerTurn).description("V2 character cap for one turn in the prompt."),
  maxFacts: z.number().default(DEFAULTS.distill.maxFacts).description("Maximum atoms extracted per run."),
  maxChars: z.number().min(1).max(160).default(DEFAULTS.distill.maxChars).description("Character cap for one atom (schema hard limit: 160)."),
  neighbors: z.number().default(DEFAULTS.distill.neighbors).description("Legacy neighbor count; v2 does no reconciliation."),
  retries: z.number().default(DEFAULTS.distill.retries).description("Legacy internal retries; v2 uses pipeline.maxAttempts."),
  extractMaxTokens: z.number().default(DEFAULTS.distill.extractMaxTokens).description("Legacy extraction maxTokens."),
  decideMaxTokens: z.number().default(DEFAULTS.distill.decideMaxTokens).description("Legacy reconciliation maxTokens."),
  maxTokens: z.number().default(DEFAULTS.distill.maxTokens).description("V2 single extraction maxTokens."),
  idleFlushMs: z.number().default(DEFAULTS.distill.idleFlushMs).description("V2 idle flush delay."),
  timeoutMs: z.number().default(DEFAULTS.distill.timeoutMs).description("Per-call LLM timeout; the default is 120000."),
  provider: z.string().default(DEFAULTS.distill.provider).description("Provider for background LLM calls; v2 requires this and model (legacy falls back)."),
  model: z.string().default(DEFAULTS.distill.model).description("Model for background LLM calls; v2 requires this and provider (legacy falls back)."),
  reasoningEffort: z.string().default(DEFAULTS.distill.reasoningEffort).description("Optional reasoning effort for distillation calls."),
}).default({});

const coreAdmissionSchema = z.union([z.const("llm-review"), z.const("evidence")])
  .description("Core admission policy: llm-review gates a bounded candidate pool; evidence ranks all eligible atoms.");
const coreSchema = z.object({
  maxItems: z.number().step(1).min(0).max(24).default(DEFAULTS.core.maxItems).description("Core capacity and injection count; 0 disables core."),
  admission: coreAdmissionSchema.default(DEFAULTS.core.admission),
  candidateItems: z.number().step(1).min(1).default(DEFAULTS.core.candidateItems).description("Core review candidate cap."),
  maxChanges: z.number().step(1).min(0).default(DEFAULTS.core.maxChanges).description("Maximum promotions and demotions per core review."),
  maxTokens: z.number().default(DEFAULTS.core.maxTokens).description("Core review output cap."),
  timeoutMs: z.number().default(DEFAULTS.core.timeoutMs).description("Core review call timeout."),
}).default({});

const injectAdmissionSchema = z.union([z.const("all"), z.const("threshold")])
  .description("Injection admission policy: all keeps current behavior; threshold applies the per-layer rerank-score floor.");
const injectSchema = z.object({
  admission: injectAdmissionSchema.default(DEFAULTS.inject.admission),
  l1Candidates: z.number().step(1).default(DEFAULTS.inject.l1Candidates).description("L1 rerank candidate count."),
  l1MaxItems: z.number().step(1).default(DEFAULTS.inject.l1MaxItems).description("L1 injection count on conversation turns; 0 disables L1 after the first turn."),
  l1MinScore: z.number().default(DEFAULTS.inject.l1MinScore).description("L1 admission floor, applied only when admission=threshold."),
  l0Candidates: z.number().step(1).default(DEFAULTS.inject.l0Candidates).description("L0 rerank candidate count."),
  l0MaxItems: z.number().step(1).default(DEFAULTS.inject.l0MaxItems).description("L0 injection count on conversation turns; 0 disables L0 after the first turn."),
  l0MinScore: z.number().default(DEFAULTS.inject.l0MinScore).description("L0 admission floor, applied only when admission=threshold."),
  seedL1MaxItems: z.number().step(1).description("L1 count on the first successful injection; defaults to l1MaxItems."),
  seedL0MaxItems: z.number().step(1).description("L0 count on the first successful injection; defaults to l0MaxItems."),
  everyTurns: z.number().step(1).default(DEFAULTS.inject.everyTurns).description("User turns between conversation injections after the first injection; 1 means every turn."),
  l0MaxCharsPerItem: z.number().default(DEFAULTS.inject.l0MaxCharsPerItem).description("Single L0 item cap after snap."),
}).default({});

const pipelineSchema = z.object({
  leaseMs: z.number().default(DEFAULTS.pipeline.leaseMs).description("Job and worker lease duration."),
  startupMaxSessions: z.number().step(1).min(1).default(DEFAULTS.pipeline.startupMaxSessions).description("Most recent sessions enqueued at startup; older history stays L0."),
  maxAttempts: z.number().step(1).min(1).default(DEFAULTS.pipeline.maxAttempts).description("Total LLM calls for one job, including max-tokens splits."),
  retryBackoffMs: z.number().default(DEFAULTS.pipeline.retryBackoffMs).description("First retry delay; later failures use exponential backoff."),
}).default({});

const maintenanceSchema = z.object({
  everyDistills: z.number().default(DEFAULTS.maintenance.everyDistills).description("Successful distills between L1 maintenance runs."),
  everyHours: z.number().default(DEFAULTS.maintenance.everyHours).description("Maximum hours between L1 maintenance runs."),
  maxCandidates: z.number().default(DEFAULTS.maintenance.maxCandidates).description("L1 maintenance candidate cap."),
  maxChanges: z.number().default(DEFAULTS.maintenance.maxChanges).description("L1 maintenance change cap."),
  neighborK: z.number().default(DEFAULTS.maintenance.neighborK).description("Nearest atoms shown per L1 candidate."),
  timeoutMs: z.number().default(DEFAULTS.maintenance.timeoutMs).description("L1 maintenance call timeout."),
  maxTokens: z.number().default(DEFAULTS.maintenance.maxTokens).description("L1 maintenance output cap."),
  capture: z.object({
    subagents: z.boolean().default(DEFAULTS.maintenance.capture.subagents).description("Capture subagent sessions as memory rows."),
    redact: z.boolean().default(DEFAULTS.maintenance.capture.redact).description("Redact credentials on the way out."),
  }).default({}),
  index: z.object({
    modelsDir: z.string().default(DEFAULTS.maintenance.index.modelsDir).description("Checkpoint cache directory."),
    embedModel: z.string().default(DEFAULTS.maintenance.index.embedModel).description("Embedding model repository id."),
    embedRevision: z.string().default(DEFAULTS.maintenance.index.embedRevision).description("Pinned embedding revision."),
    rerankModel: z.string().default(DEFAULTS.maintenance.index.rerankModel).description("Reranker repository id."),
    rerankRevision: z.string().default(DEFAULTS.maintenance.index.rerankRevision).description("Pinned reranker revision."),
    embedDir: z.string().default(DEFAULTS.maintenance.index.embedDir).description("Optional embedding checkpoint directory."),
    rerankDir: z.string().default(DEFAULTS.maintenance.index.rerankDir).description("Optional reranker checkpoint directory."),
    storageDir: z.string().default(DEFAULTS.maintenance.index.storageDir).description("Database and vector directory."),
    threads: z.number().default(DEFAULTS.maintenance.index.threads).description("ONNX intra-op threads."),
    minChunkChars: z.number().default(DEFAULTS.maintenance.index.minChunkChars).description("Skip windows shorter than this."),
    cpuMemArena: z.boolean().default(DEFAULTS.maintenance.index.cpuMemArena).description("Keep ONNX scratch buffers between batches."),
  }).default({}),
  feedback: z.object({
    likeHalfLifeDays: z.number().default(DEFAULTS.maintenance.feedback.likeHalfLifeDays).description("Half-life for startup-block like decay; 0 disables decay."),
  }).default({}),
}).default({});

export const Config = z.object({
  designVersion: z.number().min(1).max(2).default(DEFAULTS.designVersion).description("1 = legacy reviewed pipeline, 2 = distill/maintenance/core pipeline."),
  seed: seedSchema.default({}),
  cycle: cycleSchema,
  distill: distillSchema,
  core: coreSchema,
  inject: injectSchema,
  pipeline: pipelineSchema,
  maintenance: maintenanceSchema,
});

const LEGACY_KEYS = Object.keys(FLAT_DEFAULTS);

function setIfDefined(target, key, value) {
  if (value !== undefined) target[key] = value;
}

// Counts reach SQL LIMIT, array slices and loop bounds. Normalize legacy flat
// keys too: Config validates grouped fields, but flat keys and non-schema
// callers must never turn a count into a SQLite "datatype mismatch".
function count(value, fallback, { min = 0, max = Number.POSITIVE_INFINITY } = {}) {
  const number = Number(value);
  if (!Number.isFinite(number)) return fallback;
  return Math.min(max, Math.max(min, Math.trunc(number)));
}

/**
 * Merge the grouped public config with the legacy flat keys used by older
 * profiles/tests and return the flat runtime shape consumed by lib modules.
 * Grouped keys are the public form, but Config validation fills every grouped
 * default before apply() sees the config. A legacy profile therefore arrives
 * with grouped defaults that would erase its real values unless explicit flat
 * keys are re-applied last. Mixed configurations are ambiguous: the explicit
 * flat key wins; grouped keys are the supported form for new profiles.
 */
export function normalizeConfig(input = {}) {
  const cfg = { ...FLAT_DEFAULTS };

  const seed = input.seed ?? {};
  const cycle = input.cycle ?? {};
  const raw = cycle.raw ?? {};
  const knowledge = cycle.knowledge ?? {};
  const review = knowledge.review ?? {};
  const distill = input.distill ?? {};
  const core = input.core ?? {};
  const inject = input.inject ?? {};
  const pipeline = input.pipeline ?? {};
  const maintenance = input.maintenance ?? {};
  const capture = maintenance.capture ?? {};
  const index = maintenance.index ?? {};
  const feedback = maintenance.feedback ?? {};

  setIfDefined(cfg, "startBlockK", seed.startupK);
  setIfDefined(cfg, "seedK", seed.rawK);
  setIfDefined(cfg, "knowledgeSeedK", seed.knowledgeK);
  setIfDefined(cfg, "injectSubagents", cycle.injectSubagents);
  setIfDefined(cfg, "injectMaxChars", cycle.maxChars);
  setIfDefined(cfg, "perTurnK", raw.k);
  setIfDefined(cfg, "perTurnEveryTurns", raw.everyTurns);
  setIfDefined(cfg, "minScore", raw.minScore);
  setIfDefined(cfg, "pool", raw.pool);
  setIfDefined(cfg, "maxCharsPerItem", raw.maxCharsPerItem);
  setIfDefined(cfg, "rerankMaxChars", raw.rerankMaxChars);
  setIfDefined(cfg, "rerankQueryMaxTokens", raw.rerankQueryMaxTokens);
  setIfDefined(cfg, "anchorQuery", raw.anchorQuery);
  setIfDefined(cfg, "anchorMaxChars", raw.anchorMaxChars);
  setIfDefined(cfg, "anchorBelowChars", raw.anchorBelowChars);
  setIfDefined(cfg, "knowledgeEveryTurns", knowledge.everyTurns);
  setIfDefined(cfg, "knowledgeK", knowledge.k);
  setIfDefined(cfg, "knowledgeMinScore", knowledge.minScore);
  setIfDefined(cfg, "knowledgeRerank", knowledge.rerank);
  setIfDefined(cfg, "reviewReasoningEffort", review.reasoningEffort);
  setIfDefined(cfg, "reviewTimeoutMs", review.timeoutMs);
  setIfDefined(cfg, "reviewContextTurns", review.contextTurns);

  setIfDefined(cfg, "distillEnabled", distill.enabled);
  setIfDefined(cfg, "distillEveryTurns", distill.everyTurns);
  setIfDefined(cfg, "distillWindowTurns", distill.windowTurns);
  setIfDefined(cfg, "distillWindowMaxTurns", distill.windowMaxTurns);
  setIfDefined(cfg, "distillWindowMaxChars", distill.windowMaxChars);
  setIfDefined(cfg, "distillWindowMaxCharsPerTurn", distill.windowMaxCharsPerTurn);
  setIfDefined(cfg, "distillMaxFacts", distill.maxFacts);
  setIfDefined(cfg, "distillMaxChars", distill.maxChars);
  setIfDefined(cfg, "distillNeighbors", distill.neighbors);
  setIfDefined(cfg, "distillRetries", distill.retries);
  setIfDefined(cfg, "distillExtractMaxTokens", distill.extractMaxTokens);
  setIfDefined(cfg, "distillDecideMaxTokens", distill.decideMaxTokens);
  setIfDefined(cfg, "distillMaxTokens", distill.maxTokens);
  setIfDefined(cfg, "distillIdleFlushMs", distill.idleFlushMs);
  setIfDefined(cfg, "distillTimeoutMs", distill.timeoutMs);
  setIfDefined(cfg, "distillProvider", distill.provider);
  setIfDefined(cfg, "distillModel", distill.model);
  setIfDefined(cfg, "distillReasoningEffort", distill.reasoningEffort);
  setIfDefined(cfg, "coreMaxItems", core.maxItems);
  setIfDefined(cfg, "coreAdmission", core.admission);
  setIfDefined(cfg, "coreCandidateItems", core.candidateItems);
  setIfDefined(cfg, "coreMaxChanges", core.maxChanges);
  setIfDefined(cfg, "coreMaxTokens", core.maxTokens);
  setIfDefined(cfg, "coreTimeoutMs", core.timeoutMs);
  setIfDefined(cfg, "injectAdmission", inject.admission);
  setIfDefined(cfg, "injectL1Candidates", inject.l1Candidates);
  setIfDefined(cfg, "injectL1MaxItems", inject.l1MaxItems);
  setIfDefined(cfg, "injectL1MinScore", inject.l1MinScore);
  setIfDefined(cfg, "injectL0Candidates", inject.l0Candidates);
  setIfDefined(cfg, "injectL0MaxItems", inject.l0MaxItems);
  setIfDefined(cfg, "injectL0MinScore", inject.l0MinScore);
  setIfDefined(cfg, "injectL0MaxCharsPerItem", inject.l0MaxCharsPerItem);
  setIfDefined(cfg, "injectEveryTurns", inject.everyTurns);
  setIfDefined(cfg, "pipelineLeaseMs", pipeline.leaseMs);
  setIfDefined(cfg, "pipelineStartupMaxSessions", pipeline.startupMaxSessions);
  setIfDefined(cfg, "pipelineMaxAttempts", pipeline.maxAttempts);
  setIfDefined(cfg, "pipelineRetryBackoffMs", pipeline.retryBackoffMs);
  setIfDefined(cfg, "maintenanceEveryDistills", maintenance.everyDistills);
  setIfDefined(cfg, "maintenanceEveryHours", maintenance.everyHours);
  setIfDefined(cfg, "maintenanceMaxCandidates", maintenance.maxCandidates);
  setIfDefined(cfg, "maintenanceMaxChanges", maintenance.maxChanges);
  setIfDefined(cfg, "maintenanceNeighborK", maintenance.neighborK);
  setIfDefined(cfg, "maintenanceTimeoutMs", maintenance.timeoutMs);
  setIfDefined(cfg, "maintenanceMaxTokens", maintenance.maxTokens);

  setIfDefined(cfg, "captureSubagents", capture.subagents);
  setIfDefined(cfg, "redact", capture.redact);
  setIfDefined(cfg, "modelsDir", index.modelsDir);
  setIfDefined(cfg, "embedModel", index.embedModel);
  setIfDefined(cfg, "embedRevision", index.embedRevision);
  setIfDefined(cfg, "rerankModel", index.rerankModel);
  setIfDefined(cfg, "rerankRevision", index.rerankRevision);
  setIfDefined(cfg, "embedDir", index.embedDir);
  setIfDefined(cfg, "rerankDir", index.rerankDir);
  setIfDefined(cfg, "storageDir", index.storageDir);
  setIfDefined(cfg, "threads", index.threads);
  setIfDefined(cfg, "minChunkChars", index.minChunkChars);
  setIfDefined(cfg, "cpuMemArena", index.cpuMemArena);
  setIfDefined(cfg, "likeHalfLifeDays", feedback.likeHalfLifeDays);
  setIfDefined(cfg, "designVersion", input.designVersion);

  // A validated config carries every grouped default, so explicit legacy keys
  // have to win here or they are silently replaced by those defaults.
  for (const key of LEGACY_KEYS) {
    if (input[key] !== undefined) cfg[key] = input[key];
  }
  cfg.distillMaxChars = Math.min(160, Math.max(1, Math.round(Number(cfg.distillMaxChars) || 160)));
  cfg.coreMaxItems = count(cfg.coreMaxItems, 24, { max: 24 });
  cfg.coreCandidateItems = count(cfg.coreCandidateItems, 30, { min: 1 });
  cfg.coreMaxChanges = count(cfg.coreMaxChanges, 3);
  cfg.injectL1Candidates = count(cfg.injectL1Candidates, 20, { min: 1 });
  cfg.injectL1MaxItems = count(cfg.injectL1MaxItems, 8);
  cfg.injectL0Candidates = count(cfg.injectL0Candidates, 20, { min: 1 });
  cfg.injectL0MaxItems = count(cfg.injectL0MaxItems, 8);
  cfg.injectEveryTurns = count(cfg.injectEveryTurns, 1, { min: 1 });
  cfg.pipelineStartupMaxSessions = count(cfg.pipelineStartupMaxSessions, 20, { min: 1 });
  cfg.pipelineMaxAttempts = count(cfg.pipelineMaxAttempts, 3, { min: 1 });

  const seedEnabled = seed.enabled !== false;
  const cycleEnabled = cycle.enabled !== false;
  const rawEnabled = raw.enabled !== false;
  const cycleKnowledgeEnabled = knowledge.enabled !== false;
  // seed is the top-level switch for automatic injection; cycle only controls
  // the channels after the seed turn. Disabling cycle must not remove the
  // one-time startup/seed block.
  cfg.cycleEnabled = cycleEnabled;
  cfg.cycleKnowledgeEnabled = cycleKnowledgeEnabled;
  cfg.autoInject = input.autoInject !== false && seedEnabled;
  cfg.rawAutoInject = input.rawAutoInject !== false && rawEnabled;
  // The legacy knowledgeAutoInject=false switch is global (including the
  // startup/seed knowledge); cycle.knowledge.enabled only controls the periodic
  // channel, mirroring cycle.raw.enabled. Seed knowledge must survive a disable
  // of the latter.
  cfg.knowledgeAutoInject = input.knowledgeAutoInject !== false;
  if (!cfg.knowledgeAutoInject) {
    cfg.startBlockK = 0;
    cfg.knowledgeSeedK = 0;
    cfg.knowledgeK = 0;
  } else if (!cycleKnowledgeEnabled) {
    cfg.knowledgeK = 0;
  }
  if (!cfg.rawAutoInject) cfg.perTurnK = 0;
  cfg.perTurnEveryTurns = Math.max(1, Math.round(Number(cfg.perTurnEveryTurns) || 1));
  // V2 seed/cycle split. Seed counts are optional so an existing profile that
  // only sets l1MaxItems/l0MaxItems keeps using the same count on the first
  // turn. A seed count of 0 is explicit and skips that channel on turn one.
  cfg.injectSeedL1MaxItems = count(inject.seedL1MaxItems ?? cfg.injectL1MaxItems, cfg.injectL1MaxItems);
  cfg.injectSeedL0MaxItems = count(inject.seedL0MaxItems ?? cfg.injectL0MaxItems, cfg.injectL0MaxItems);
  // Legacy flat keys bypass the grouped schema, so normalize the two policy
  // names and score floors here as well.
  if (!["all", "threshold"].includes(cfg.injectAdmission)) cfg.injectAdmission = "all";
  if (!["llm-review", "evidence"].includes(cfg.coreAdmission)) cfg.coreAdmission = "llm-review";
  cfg.injectL1MinScore = Number.isFinite(Number(cfg.injectL1MinScore)) ? Number(cfg.injectL1MinScore) : 0;
  cfg.injectL0MinScore = Number.isFinite(Number(cfg.injectL0MinScore)) ? Number(cfg.injectL0MinScore) : 0;
  return cfg;
}
