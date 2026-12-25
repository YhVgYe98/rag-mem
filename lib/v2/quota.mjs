// Count-only quota stage. Admission decides membership/order; this stage only
// takes the first N items. It must not re-score, re-filter or call a model.
export function takeFirstN(items, maxItems) {
  const list = Array.isArray(items) ? items : [];
  const limit = Number(maxItems);
  if (!Number.isFinite(limit)) return list.slice();
  return list.slice(0, Math.max(0, Math.trunc(limit)));
}
