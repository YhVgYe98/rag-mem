// Durable worker for distillation, L1 maintenance and core review. Only this
// module calls an LLM. A single global lease serializes processes; each job also
// has its own lease token so a stale worker cannot apply after a takeover.
import crypto from "node:crypto";
import { callLlmText } from "../aux-llm.mjs";
import { selectReviewRoute } from "../review.mjs";
import {
  countTurnsAfter,
  getDistillCursor,
  getMeta,
  listUndistilledSessions,
  setMeta,
} from "../store.mjs";
import { runCoreReview } from "./core.mjs";
import {
  applyDistillBatch,
  buildDistillWindow,
  consumeOneTurn,
  DISTILL_SYSTEM,
  DistillApplyError,
  DistillParseError,
  parseDistillResponse,
  renderDistillPrompt,
} from "./distill.mjs";
import { recordAtomAudit } from "./knowledge.mjs";
import { runMaintenance } from "./maintenance.mjs";

const GLOBAL_LEASE = "worker_lease";
const COUNT_KEY = "maintenance_distill_count";
const LAST_KEY = "maintenance_last_success";
export const GLOBAL_SCOPE = { harness: "*", session_id: "*" };

function nowMs() {
  return Date.now();
}

function readLease(db) {
  try {
    return JSON.parse(getMeta(db, GLOBAL_LEASE) ?? "null");
  } catch {
    return null;
  }
}

function writeLease(db, value) {
  setMeta(db, GLOBAL_LEASE, JSON.stringify(value));
}

export function enqueueJob(db, { kind, harness = null, sessionId = null, nextRunAt = nowMs() } = {}) {
  const h = harness == null ? "*" : String(harness);
  const s = sessionId == null ? "*" : String(sessionId);
  const ts = nowMs();
  const runAt = Number(nextRunAt) || ts;
  const ownTransaction = !db.isTransaction;
  if (ownTransaction) db.exec("BEGIN IMMEDIATE");
  try {
    const existing = db.prepare(
      "SELECT id FROM pipeline_jobs WHERE kind = ? AND harness = ? AND session_id = ? AND status = 'pending'",
    ).get(String(kind), h, s);
    if (existing) {
      db.prepare("UPDATE pipeline_jobs SET next_run_at = MIN(next_run_at, ?), updated_at = ? WHERE id = ? AND status = 'pending'").run(runAt, ts, Number(existing.id));
      if (ownTransaction) db.exec("COMMIT");
      return Number(existing.id);
    }
    const info = db.prepare(
      "INSERT OR IGNORE INTO pipeline_jobs (kind, harness, session_id, status, attempts, next_run_at, lease_until, lease_token, last_error, created_at, updated_at) VALUES (?, ?, ?, 'pending', 0, ?, NULL, NULL, NULL, ?, ?)",
    ).run(String(kind), h, s, runAt, ts, ts);
    let id = Number(info.lastInsertRowid);
    if (Number(info.changes ?? 0) === 0) {
      // A concurrent caller inserted the pending row first (INSERT OR IGNORE).
      const row = db.prepare("SELECT id FROM pipeline_jobs WHERE kind = ? AND harness = ? AND session_id = ? AND status = 'pending'").get(String(kind), h, s);
      id = Number(row?.id);
      if (id) db.prepare("UPDATE pipeline_jobs SET next_run_at = MIN(next_run_at, ?), updated_at = ? WHERE id = ? AND status = 'pending'").run(runAt, ts, id);
    }
    if (ownTransaction) db.exec("COMMIT");
    return id;
  } catch (err) {
    if (ownTransaction) db.exec("ROLLBACK");
    throw err;
  }
}

function recoverExpiredRunning(db, { maxAttempts = 3, now = nowMs() } = {}) {
  // A running job may have a pending sibling: a turn/end enqueued one while
  // the job was in flight. Recovering the running row would violate the
  // partial unique index, so retire it first and keep the pending sibling.
  db.prepare(
    "UPDATE pipeline_jobs SET status = 'failed', lease_until = NULL, lease_token = NULL, last_error = COALESCE(last_error, 'recovered with a pending sibling'), updated_at = ? WHERE status = 'running' AND (lease_until IS NULL OR lease_until < ?) AND EXISTS (SELECT 1 FROM pipeline_jobs p WHERE p.kind = pipeline_jobs.kind AND p.harness = pipeline_jobs.harness AND p.session_id = pipeline_jobs.session_id AND p.status = 'pending')",
  ).run(now, now);
  db.prepare(
    "UPDATE pipeline_jobs SET status = 'pending', lease_until = NULL, lease_token = NULL, next_run_at = ?, updated_at = ? WHERE status = 'running' AND (lease_until IS NULL OR lease_until < ?)",
  ).run(now, now, now);
  db.prepare(
    "UPDATE pipeline_jobs SET status = 'failed', lease_until = NULL, lease_token = NULL, updated_at = ? WHERE status = 'pending' AND attempts >= ?",
  ).run(now, Math.max(1, Number(maxAttempts) || 3));
}

export function recoverJobs(db, { maxAttempts = 3, now = nowMs() } = {}) {
  db.exec("BEGIN IMMEDIATE");
  try {
    recoverExpiredRunning(db, { maxAttempts, now });
    db.exec("COMMIT");
  } catch (err) {
    db.exec("ROLLBACK");
    throw err;
  }
}

function claimJob(db, { owner, leaseMs = 600000, now = nowMs(), maxAttempts = 3 } = {}) {
  db.exec("BEGIN IMMEDIATE");
  try {
    // Recover expired running jobs before looking for work, so a live peer can
    // reclaim a dead worker's lease without restarting.
    recoverExpiredRunning(db, { maxAttempts, now });
    const current = readLease(db);
    if (current && Number(current.expires_at) > now && current.owner !== owner) {
      db.exec("COMMIT");
      return null;
    }
    writeLease(db, { owner, expires_at: now + leaseMs });
    const job = db.prepare(
      "SELECT * FROM pipeline_jobs WHERE status = 'pending' AND next_run_at <= ? ORDER BY next_run_at ASC, id ASC LIMIT 1",
    ).get(now);
    if (!job) {
      writeLease(db, { owner, expires_at: now });
      db.exec("COMMIT");
      return null;
    }
    const token = crypto.randomUUID();
    db.prepare(
      "UPDATE pipeline_jobs SET status = 'running', attempts = attempts + 1, lease_until = ?, lease_token = ?, updated_at = ? WHERE id = ? AND status = 'pending'",
    ).run(now + leaseMs, token, now, Number(job.id));
    db.exec("COMMIT");
    return { ...job, attempts: Number(job.attempts) + 1, lease_token: token, owner };
  } catch (err) {
    db.exec("ROLLBACK");
    throw err;
  }
}

function releaseGlobalLease(db, owner) {
  try {
    db.exec("BEGIN IMMEDIATE");
    const current = readLease(db);
    if (current?.owner === owner) writeLease(db, { owner, expires_at: 0 });
    db.exec("COMMIT");
  } catch (err) {
    try { db.exec("ROLLBACK"); } catch {}
    // A test or shutdown may close the store before the last tick unwinds.
    if (/database is not open/i.test(String(err?.message))) return;
    throw err;
  }
}

function storedError(error) {
  if (error == null) return "";
  const code = error?.code == null ? "" : String(error.code);
  return (code ? code + ": " : "") + String(error?.message ?? error);
}

function finishJob(db, job, { ok, error = null, maxAttempts = 3, backoffMs = 30000, now = nowMs() } = {}) {
  if (!job || !Number.isInteger(Number(job.id)) || !job.lease_token) return;
  db.exec("BEGIN IMMEDIATE");
  try {
    const id = Number(job.id);
    const token = String(job.lease_token);
    if (ok) {
      db.prepare("UPDATE pipeline_jobs SET status = 'done', lease_until = NULL, lease_token = NULL, last_error = NULL, updated_at = ? WHERE id = ? AND lease_token = ?").run(now, id, token);
      db.exec("COMMIT");
      return;
    }
    const attempts = Number(job.attempts) || 1;
    if (attempts < Math.max(1, Number(maxAttempts) || 3)) {
      const sibling = db.prepare(
        "SELECT id FROM pipeline_jobs WHERE kind = ? AND harness = ? AND session_id = ? AND status = 'pending' AND id <> ? LIMIT 1",
      ).get(String(job.kind), String(job.harness), String(job.session_id), id);
      if (sibling) {
        // A turn/end enqueued a pending sibling while this job was running.
        // Retrying this row would violate the pending-unique index; let the
        // sibling run now and retire this attempt.
        const changed = db.prepare("UPDATE pipeline_jobs SET status = 'done', lease_until = NULL, lease_token = NULL, last_error = ?, updated_at = ? WHERE id = ? AND lease_token = ?").run(storedError(error).slice(0, 1000), now, id, token);
        if (Number(changed.changes ?? 0) > 0) {
          db.prepare("UPDATE pipeline_jobs SET next_run_at = MIN(next_run_at, ?), updated_at = ? WHERE id = ? AND status = 'pending'").run(now, now, Number(sibling.id));
        }
      } else {
        const delay = Math.max(1000, Number(backoffMs) || 30000) * Math.pow(2, Math.max(0, attempts - 1));
        db.prepare("UPDATE pipeline_jobs SET status = 'pending', next_run_at = ?, lease_until = NULL, lease_token = NULL, last_error = ?, updated_at = ? WHERE id = ? AND lease_token = ?").run(now + delay, storedError(error).slice(0, 1000), now, id, token);
      }
    } else {
      db.prepare("UPDATE pipeline_jobs SET status = 'failed', lease_until = NULL, lease_token = NULL, last_error = ?, updated_at = ? WHERE id = ? AND lease_token = ?").run(storedError(error).slice(0, 1000), now, id, token);
    }
    db.exec("COMMIT");
  } catch (err) {
    db.exec("ROLLBACK");
    throw err;
  }
}

function routeFor(cfg) {
  return selectReviewRoute({
    distillProvider: cfg?.distillProvider,
    distillModel: cfg?.distillModel,
    modelSelection: null,
    log: null,
  });
}

export function createPipeline({ db, cfg, l0, llm = null, logger = null, warnOnce = () => {}, embedVer, model = null }) {
  const owner = crypto.randomUUID();
  const controller = new AbortController();
  let timer = null;
  const idleTimers = new Map();
  // Inner retries can spend 3 x 120s before apply; keep the lease longer than
  // the whole job so a slow model does not make a live worker look dead.
  const leaseMs = Math.max(600000, Number(cfg.pipelineLeaseMs) || 600000);
  const maxAttempts = Math.max(1, Number(cfg.pipelineMaxAttempts) || 3);
  const backoffMs = Math.max(1000, Number(cfg.pipelineRetryBackoffMs) || 30000);

  async function callModel() {
    const route = routeFor(cfg);
    if (!route) throw new Error("no distillation model route configured");
    return route;
  }

  async function runDistill(job, leaseCheck = null) {
    const harness = String(job.harness);
    const sessionId = String(job.session_id);
    const route = await callModel();
    const cursor = getDistillCursor(db, sessionId, harness);
    const planned = buildDistillWindow(db, {
      harness,
      sessionId,
      cursor,
      maxTurns: Number(cfg.distillWindowMaxTurns ?? 12),
      maxChars: Number(cfg.distillWindowMaxChars ?? 12000),
      perTurnChars: Number(cfg.distillWindowMaxCharsPerTurn ?? 6000),
    });
    if (planned.turns.length === 0) return { ok: true, empty: true };
    let turns = planned.turns;
    let lastError = null;
    // One durable call budget per job, not per claim. max-tokens splits and
    // transient retries all consume the same counter, so a queued retry cannot
    // refill it.
    const persistedCalls = Number.isInteger(Number(job.id))
      ? Number(db.prepare("SELECT llm_calls FROM pipeline_jobs WHERE id = ?").get(Number(job.id))?.llm_calls ?? 0)
      : 0;
    let callsUsed = Math.max(0, Number(job.llm_calls) || 0, persistedCalls);
    for (let attempt = 0; callsUsed < maxAttempts; attempt += 1) {
      try {
        if (Number.isInteger(Number(job.id))) {
          const reserved = db.prepare("UPDATE pipeline_jobs SET llm_calls = llm_calls + 1, updated_at = ? WHERE id = ? AND status = 'running' AND lease_token = ?").run(nowMs(), Number(job.id), String(job.lease_token));
          if (Number(reserved.changes ?? 0) === 0) return { ok: false, retry: true, error: new Error("job lease lost before LLM call") };
        }
        callsUsed += 1;
        const response = await callLlmText({
          llm,
          route,
          system: DISTILL_SYSTEM,
          prompt: renderDistillPrompt(turns, { maxFacts: cfg.distillMaxFacts }),
          maxTokens: Number(cfg.distillMaxTokens ?? 2000),
          timeoutMs: Number(cfg.distillTimeoutMs ?? 30000),
          sessionId,
          sourceKind: "rag-mem-distill-v2",
          signal: controller.signal,
          timeoutMessage: "distillation timeout",
          abortedMessage: "distillation aborted",
        });
        const facts = parseDistillResponse(response.text, { maxFacts: cfg.distillMaxFacts, maxChars: cfg.distillMaxChars });
        let embeddings = [];
        if (facts.length > 0) {
          const embedder = await l0.ensureEmbedder();
          const embedded = await embedder.embed(facts.map((fact) => fact.text));
          embeddings = embedded.map((entry) => entry.vec);
          if (embeddings.length !== facts.length) throw new Error("embedding count " + embeddings.length + " does not match fact count " + facts.length);
        }
        await applyDistillBatch(db, {
          harness,
          sessionId,
          turns,
          facts,
          embeddings,
          embedVer,
          expectedCursor: cursor,
          coveredSeq: turns[turns.length - 1].seq,
          model: route.model,
          job,
          leaseToken: job.lease_token,
        });
        return { ok: true, facts: facts.length, turns: turns.length };
      } catch (err) {
        lastError = err;
        if (err instanceof DistillApplyError && (err.code === "WINDOW_RETIRED" || err.code === "STALE_CURSOR")) {
          return { ok: false, retry: true, error: err };
        }
        if (err?.code === "AUX_MAX_TOKENS" && turns.length > 1) {
          turns = turns.slice(0, Math.max(1, Math.ceil(turns.length / 2)));
          continue;
        }
        if (!(err instanceof DistillParseError) && err?.code !== "AUX_MAX_TOKENS") {
          // Auth, request, network, timeout and storage errors are not the
          // model's fault; keep the cursor and let backoff retry.
          return { ok: false, retry: true, error: err };
        }
      }
    }
    // Deterministic output failure after all attempts: consume only the oldest
    // turn so one bad window cannot stall the session forever. A transient
    // failure that happened to spend the last call must still leave the cursor
    // alone; the previous claim's error code is in pipeline_jobs.last_error.
    const previousDeterministic = /^(DISTILL_PARSE|AUX_MAX_TOKENS):/.test(String(job.last_error ?? ""));
    const deterministic = lastError instanceof DistillParseError
      || lastError?.code === "AUX_MAX_TOKENS"
      || previousDeterministic;
    if (!deterministic) return { ok: false, retry: true, error: lastError ?? new Error("distill failed without a deterministic error") };
    if (leaseCheck && !leaseCheck()) return { ok: false, retry: true, error: new Error("distill lease lost before failure consumption") };
    try {
      consumeOneTurn(db, { harness, sessionId, turn: turns[0], expectedCursor: cursor, model: route.model, error: lastError?.message ?? "distill failed", job, leaseToken: job.lease_token });
      warnOnce("distill-consume", "memory: distillation consumed turn " + turns[0].id + " after repeated failure: " + String(lastError?.message ?? ""));
      return { ok: true, consumed: true };
    } catch (err) {
      return { ok: false, retry: true, error: err };
    }
  }

  async function runMaintenanceJob(job) {
    const route = await callModel();
    const assertLease = () => Boolean(db.prepare("SELECT 1 FROM pipeline_jobs WHERE id = ? AND status = 'running' AND lease_token = ? AND lease_until > ?").get(Number(job.id), String(job.lease_token), nowMs()));
    const result = await runMaintenance(db, {
      cfg,
      embedVer,
      model: route.model,
      logger,
      assertLease,
      callLlm: async ({ system, prompt, maxTokens }) => callLlmText({
        llm,
        route,
        system,
        prompt,
        maxTokens,
        timeoutMs: Number(cfg.maintenanceTimeoutMs ?? 120000),
        sourceKind: "rag-mem-maintenance-v2",
        signal: controller.signal,
        timeoutMessage: "maintenance timeout",
        abortedMessage: "maintenance aborted",
      }),
      embed: async (texts) => {
        const embedder = await l0.ensureEmbedder();
        const embedded = await embedder.embed(texts);
        return embedded.map((entry) => entry.vec);
      },
    });
    finishJob(db, job, { ok: true, maxAttempts, backoffMs });
    setMeta(db, COUNT_KEY, "0");
    setMeta(db, LAST_KEY, String(nowMs()));
    enqueueJob(db, { kind: "core" });
    return { ok: true, result };
  }

  async function runCoreJob(job) {
    if (Math.max(0, Math.trunc(Number(cfg?.coreMaxItems ?? 24) || 0)) === 0) {
      return { ok: true, skipped: "core-disabled" };
    }
    const useLlm = String(cfg?.coreAdmission ?? "llm-review") === "llm-review";
    // evidence admission is pure local sorting; it must still work when no
    // provider route is configured.
    const route = useLlm ? await callModel() : null;
    const assertLease = () => Boolean(db.prepare("SELECT 1 FROM pipeline_jobs WHERE id = ? AND status = 'running' AND lease_token = ? AND lease_until > ?").get(Number(job.id), String(job.lease_token), nowMs()));
    const result = await runCoreReview(db, {
      cfg,
      model: route?.model ?? null,
      logger,
      assertLease,
      callLlm: useLlm ? async ({ system, prompt, maxTokens }) => callLlmText({
        llm,
        route,
        system,
        prompt,
        maxTokens,
        timeoutMs: Number(cfg.coreTimeoutMs ?? 120000),
        sourceKind: "rag-mem-core-v2",
        signal: controller.signal,
        timeoutMessage: "core review timeout",
        abortedMessage: "core review aborted",
      }) : null,
    });
    return { ok: true, result };
  }

  async function execute(job) {
    const leaseAlive = () => Boolean(db.prepare("SELECT 1 FROM pipeline_jobs WHERE id = ? AND status = 'running' AND lease_token = ? AND lease_until > ?").get(Number(job.id), String(job.lease_token), nowMs()));
    try {
      if (job.kind === "distill") {
        const result = await runDistill(job, leaseAlive);
        if (result.ok) {
          if (!result.empty && !result.consumed) {
            const count = Number(getMeta(db, COUNT_KEY) ?? 0) + 1;
            setMeta(db, COUNT_KEY, String(count));
            const last = Number(getMeta(db, LAST_KEY) ?? 0);
            if (count >= Math.max(1, Number(cfg.maintenanceEveryDistills ?? 4)) || nowMs() - last >= Math.max(1, Number(cfg.maintenanceEveryHours ?? 24)) * 3_600_000) {
              enqueueJob(db, { kind: "maintenance" });
            }
          } else {
            finishJob(db, job, { ok: true, maxAttempts, backoffMs });
          }
          const cursor = getDistillCursor(db, String(job.session_id), String(job.harness));
          if (countTurnsAfter(db, { harness: String(job.harness), sessionId: String(job.session_id), afterSeq: cursor }) > 0) {
            enqueueJob(db, { kind: "distill", harness: String(job.harness), sessionId: String(job.session_id) });
          }
          return result;
        }
        finishJob(db, job, { ok: false, error: result.error, maxAttempts, backoffMs });
        return result;
      }
      if (job.kind === "maintenance") {
        // runMaintenanceJob already marks the job done; a throw is a failure.
        return await runMaintenanceJob(job);
      }
      if (job.kind === "core") {
        const result = await runCoreJob(job);
        finishJob(db, job, { ok: true, maxAttempts, backoffMs });
        return result;
      }
      finishJob(db, job, { ok: true, maxAttempts, backoffMs });
      return { ok: true, ignored: true };
    } catch (err) {
      logger?.warn?.("memory pipeline " + job.kind + " failed: " + err.message);
      recordAtomAudit(db, { knowledgeId: "pipeline", op: "archive", detail: String(job.kind) + " job " + job.id + " failed: " + String(err.message).slice(0, 500), reason: "pipeline failure", model: null, ts: nowMs() });
      finishJob(db, job, { ok: false, error: err, maxAttempts, backoffMs });
      return { ok: false, error: err };
    }
  }

  let inflight = null;
  let closed = false;
  function tick() {
    if (inflight) return inflight;
    inflight = (async () => {
      try {
        for (let i = 0; i < 4 && !closed; i += 1) {
          const job = claimJob(db, { owner, leaseMs, maxAttempts });
          if (!job) break;
          try {
            await execute(job);
          } finally {
            releaseGlobalLease(db, owner);
          }
        }
      } catch (err) {
        logger?.warn?.("memory pipeline tick failed: " + err.message);
      }
    })().finally(() => { inflight = null; });
    return inflight;
  }

  function scheduleIdle(harness, sessionId) {
    if (closed) return;
    const key = harness + "\u0000" + sessionId;
    if (idleTimers.has(key)) clearTimeout(idleTimers.get(key));
    const timer = setTimeout(() => {
      idleTimers.delete(key);
      try {
        const cursor = getDistillCursor(db, sessionId, harness);
        if (countTurnsAfter(db, { harness, sessionId, afterSeq: cursor }) > 0) enqueueJob(db, { kind: "distill", harness, sessionId });
      } catch (err) {
        logger?.warn?.("memory idle flush failed: " + err.message);
      }
    }, Math.max(1000, Number(cfg.distillIdleFlushMs ?? 45000)));
    timer.unref?.();
    idleTimers.set(key, timer);
  }

  function onTurnEnd(harness = "dsh", sessionId) {
    if (closed || !cfg.distillEnabled || !sessionId) return;
    try {
      const cursor = getDistillCursor(db, String(sessionId), harness);
      const pending = countTurnsAfter(db, { harness, sessionId: String(sessionId), afterSeq: cursor });
      if (pending >= Math.max(1, Number(cfg.distillEveryTurns ?? 5))) {
        enqueueJob(db, { kind: "distill", harness, sessionId });
        const key = harness + "\u0000" + sessionId;
        if (idleTimers.has(key)) {
          clearTimeout(idleTimers.get(key));
          idleTimers.delete(key);
        }
      } else if (pending > 0) {
        scheduleIdle(harness, String(sessionId));
      }
    } catch (err) {
      logger?.warn?.("memory turn/end queue failed: " + err.message);
    }
  }

  function start() {
    try {
      recoverJobs(db, { maxAttempts });
      const last = Number(getMeta(db, LAST_KEY) ?? 0);
      if (nowMs() - last >= Math.max(1, Number(cfg.maintenanceEveryHours ?? 24)) * 3_600_000) enqueueJob(db, { kind: "maintenance" });
      if (cfg.distillEnabled !== false) {
        // Startup is deliberately bounded: old imported history remains searchable
        // as L0, and only the most recently active sessions are backfilled into L1.
        const recent = listUndistilledSessions(db, { limit: Math.max(1, Math.trunc(Number(cfg.pipelineStartupMaxSessions ?? 20) || 20)) });
        for (const row of recent) enqueueJob(db, { kind: "distill", harness: row.harness, sessionId: row.session_id });
      }
      // Evidence admission is local and route-free. Give it an independent
      // startup trigger; otherwise its only producer is a successful LLM
      // maintenance run, which cannot happen without a route.
      if (Math.max(0, Math.trunc(Number(cfg.coreMaxItems ?? 24) || 0)) > 0
        && String(cfg.coreAdmission ?? "llm-review") === "evidence") {
        enqueueJob(db, { kind: "core" });
      }
    } catch (err) {
      // A broken queue must not disable capture, tools and core injection; the
      // tick loop keeps retrying while the rest of the plugin stays available.
      logger?.warn?.("memory pipeline start degraded: " + err.message);
    }
    timer = setInterval(() => { void tick(); }, 2000);
    timer.unref?.();
    void tick();
  }

  async function close() {
    closed = true;
    controller.abort(new Error("disposing"));
    if (timer) clearInterval(timer);
    timer = null;
    for (const value of idleTimers.values()) clearTimeout(value);
    idleTimers.clear();
    await inflight?.catch(() => {});
    releaseGlobalLease(db, owner);
  }

  return { start, tick, onTurnEnd, close, enqueueJob, runDistill, runMaintenanceJob, runCoreJob };
}
