// Per-turn injection admission. A policy decides which already-scored
// candidates are admitted and preserves their relevance order. It never sees
// the per-layer item quota and never truncates; that is the quota stage's job.
const POLICIES = ["all", "threshold"];

function scoreOf(candidate) {
  const rerankRaw = candidate?.rerankScore;
  const rerank = rerankRaw == null ? Number.NaN : Number(rerankRaw);
  if (Number.isFinite(rerank)) return rerank;
  const cosineRaw = candidate?.score;
  const cosine = cosineRaw == null ? Number.NaN : Number(cosineRaw);
  return Number.isFinite(cosine) ? cosine : Number.NEGATIVE_INFINITY;
}

function thresholdFor(options, layer) {
  const raw = layer === "l0" ? options?.l0MinScore : options?.l1MinScore;
  const value = Number(raw ?? 0);
  return Number.isFinite(value) ? value : 0;
}

/**
 * Create an admission policy for the per-turn L1/L0 path.
 *
 * The returned admit() takes:
 *   { layer, query, candidates, context }
 * and returns:
 *   { admitted: candidates[], diagnostics }
 *
 * It does not receive maxItems/seed counts. The caller applies takeFirstN after
 * admission, so one policy can be reused for seed and conversation turns.
 */
export function createInjectionAdmission(options = {}) {
  const policy = String(options.policy ?? "all");
  if (!POLICIES.includes(policy)) {
    throw new Error("unknown injection admission policy: " + policy);
  }

  if (policy === "all") {
    return {
      name: policy,
      admit({ candidates } = {}) {
        const admitted = Array.isArray(candidates) ? candidates.slice() : [];
        return { admitted, diagnostics: { policy, count: admitted.length } };
      },
    };
  }

  return {
    name: policy,
    admit({ layer, candidates } = {}) {
      const list = Array.isArray(candidates) ? candidates : [];
      const cutoff = thresholdFor(options, layer);
      const admitted = list.filter((candidate) => scoreOf(candidate) >= cutoff);
      return { admitted, diagnostics: { policy, layer, cutoff, count: admitted.length } };
    },
  };
}
