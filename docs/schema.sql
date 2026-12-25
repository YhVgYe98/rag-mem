-- rag-mem storage schema. The turn archive is an append-only derivative of
-- the harness session files: chunk/vector rows can be dropped and rebuilt, but
-- knowledge/audit/like/review rows are LLM-produced and cannot be recreated
-- from session files alone. Back up the database before dropping it.
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

-- One conversation turn: the user message plus the assistant reply that
-- follows it. `text` is the exact merged text that is chunked, embedded and
-- injected, so it is the only field retrieval depends on.
CREATE TABLE IF NOT EXISTS turn (
  id          INTEGER PRIMARY KEY,
  harness     TEXT    NOT NULL,           -- pi | opencode | dsh | hermes
  session_id  TEXT    NOT NULL,
  turn_key    TEXT    NOT NULL,           -- harness-native turn id
  seq         INTEGER NOT NULL,           -- order within the session
  project     TEXT,
  cwd         TEXT,
  ts          INTEGER,                    -- epoch ms, turn start
  user_text   TEXT    NOT NULL,
  asst_text   TEXT    NOT NULL,
  text        TEXT    NOT NULL,
  chars       INTEGER NOT NULL,
  hash        TEXT    NOT NULL,           -- SHA-1(text); one active row per hash (partial unique index), inactive history copies may repeat
  state       TEXT    NOT NULL DEFAULT 'active',  -- active | skipped | rewound | forgotten
  UNIQUE (harness, session_id, turn_key)
);
CREATE INDEX IF NOT EXISTS turn_state   ON turn(state);
CREATE INDEX IF NOT EXISTS turn_session ON turn(harness, session_id, seq);
CREATE INDEX IF NOT EXISTS turn_hash    ON turn(hash);
-- The durable guard is a partial unique index on (hash) WHERE state='active'
-- (turn_hash_active), installed by openStore after the one-time dedupe; it is
-- not declared here because old databases may still hold duplicate active rows.

-- 256-token windows over the whole turn.text (stride 224); the chunker disables
-- the tokenizer's model-level truncation. char_start/char_end are UTF-16 indices
-- into turn.text (JS String.prototype.slice semantics) so the assembler can
-- re-cut a natural paragraph around a hit without splitting surrogate pairs.
CREATE TABLE IF NOT EXISTS chunk (
  id          INTEGER PRIMARY KEY,
  turn_id     INTEGER NOT NULL REFERENCES turn(id) ON DELETE CASCADE,
  idx         INTEGER NOT NULL,
  char_start  INTEGER NOT NULL,
  char_end    INTEGER NOT NULL,
  ntok        INTEGER NOT NULL,
  text        TEXT    NOT NULL,
  vec_index   INTEGER,                    -- row offset in vectors-<embed_ver>.f32
  state       TEXT    NOT NULL DEFAULT 'pending', -- pending | indexed | rewound (forgotten turns delete their chunks)
  UNIQUE (turn_id, idx)
);
CREATE INDEX IF NOT EXISTS chunk_state ON chunk(state);
CREATE INDEX IF NOT EXISTS chunk_turn  ON chunk(turn_id);

CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL);

-- Long-term knowledge atoms distilled from recent conversation windows. Unlike
-- turn rows these are mutable: UPDATE rewrites the text in place (retrieval is
-- re-embedded from the new text), DELETE removes the row outright; every
-- mutation leaves an audit row so a wrong merge/delete can be explained.
CREATE TABLE IF NOT EXISTS knowledge (
  id           TEXT PRIMARY KEY,
  scope        TEXT    NOT NULL DEFAULT 'global', -- legacy compatibility; v2 ignores it
  text         TEXT    NOT NULL,           -- atomic fact, <= 160 visible chars
  context      TEXT,                       -- legacy compatibility; v2 ignores it
  type         TEXT    NOT NULL,           -- legacy compatibility; v2 uses kind
  importance   INTEGER NOT NULL DEFAULT 2, -- legacy compatibility; v2 ignores it
  hash         TEXT    NOT NULL,           -- normalized-text lookup key; NOT unique
  source_turns TEXT    NOT NULL,           -- JSON array, full evidence set (no 20-row truncation)
  created_at   INTEGER NOT NULL,           -- legacy compatibility; v2 uses source_turns/audit
  updated_at   INTEGER NOT NULL,
  embed_ver    TEXT,                       -- basename of the embedding checkpoint directory
  embedding    BLOB,                       -- Float32Array of the normalized cosine vector
  kind         TEXT,                       -- preference | fact | decision | procedure | lesson; display only
  active_until INTEGER,                    -- NULL = no planned expiry; past = retired
  superseded_by TEXT,                      -- link to the winning atom; never a read filter
  core_rank    INTEGER,                    -- NULL = L1; 1..24 = core candidate
  CHECK (length(text) <= 160),
  CHECK (core_rank IS NULL OR (core_rank >= 1 AND core_rank <= 24))
);
CREATE INDEX IF NOT EXISTS knowledge_scope ON knowledge(scope);
CREATE INDEX IF NOT EXISTS knowledge_embed_ver ON knowledge(embed_ver);
CREATE INDEX IF NOT EXISTS knowledge_hash ON knowledge(hash);
CREATE INDEX IF NOT EXISTS knowledge_active ON knowledge(active_until);
CREATE UNIQUE INDEX IF NOT EXISTS knowledge_core_rank ON knowledge(core_rank) WHERE core_rank IS NOT NULL;

CREATE TABLE IF NOT EXISTS knowledge_audit (
  id           INTEGER PRIMARY KEY,
  knowledge_id TEXT    NOT NULL,
  op           TEXT    NOT NULL,           -- add | update | delete
  old_text     TEXT,
  new_text     TEXT,
  detail       TEXT,                       -- core_rank/active_until and other non-text changes
  reason       TEXT,
  model        TEXT,
  ts           INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS knowledge_audit_kid ON knowledge_audit(knowledge_id);

-- One row per "this atom was useful" signal. Likes only feed the startup block;
-- they never change ordinary recall ranking. Timestamps are kept so the startup
-- selector can decay old signals instead of counting lifetime totals.
CREATE TABLE IF NOT EXISTS knowledge_like (
  id           INTEGER PRIMARY KEY,
  knowledge_id TEXT    NOT NULL,
  session_id   TEXT,
  source       TEXT    NOT NULL,           -- seed | auto | manual
  ts           INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS knowledge_like_kid ON knowledge_like(knowledge_id, ts);

-- The review decision for one candidate atom. The atom text is not duplicated
-- here; this is an audit of why a candidate was injected/dropped and liked.
CREATE TABLE IF NOT EXISTS knowledge_review (
  id           INTEGER PRIMARY KEY,
  knowledge_id TEXT    NOT NULL,
  session_id   TEXT,
  source       TEXT    NOT NULL,           -- seed | auto | manual
  label        TEXT    NOT NULL,           -- irrelevant | relevant | relevant_useful
  query        TEXT,
  model        TEXT,
  ts           INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS knowledge_review_kid ON knowledge_review(knowledge_id, ts);

-- Per-session distillation progress: every active turn with seq > last_seq is
-- pending evidence for the next run. Persisted so a restart neither re-spends
-- tokens on the same window nor loses knowledge from it.
CREATE TABLE IF NOT EXISTS distill_cursor (
  harness    TEXT    NOT NULL DEFAULT 'dsh',
  session_id TEXT    NOT NULL,
  last_seq   INTEGER NOT NULL,
  updated_at INTEGER NOT NULL,
  PRIMARY KEY (harness, session_id)
);

-- Background jobs are durable so a restart neither loses a pending distillation
-- nor re-runs a completed one. One worker lease (meta.worker_lease) serializes all
-- writers across processes; this table only serializes per-session work.
CREATE TABLE IF NOT EXISTS pipeline_jobs (
  id          INTEGER PRIMARY KEY,
  kind        TEXT    NOT NULL,            -- distill | maintenance | core
  harness     TEXT,
  session_id  TEXT,
  status      TEXT    NOT NULL DEFAULT 'pending', -- pending | running | done | failed
  attempts    INTEGER NOT NULL DEFAULT 0,
  llm_calls   INTEGER NOT NULL DEFAULT 0,  -- lifetime LLM calls for this job (max pipeline.maxAttempts)
  next_run_at INTEGER NOT NULL,
  lease_until INTEGER,
  lease_token TEXT,
  last_error  TEXT,
  created_at  INTEGER NOT NULL,
  updated_at  INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS pipeline_jobs_due ON pipeline_jobs(status, next_run_at);
CREATE UNIQUE INDEX IF NOT EXISTS pipeline_jobs_pending
  ON pipeline_jobs(kind, harness, session_id)
  WHERE status = 'pending';
