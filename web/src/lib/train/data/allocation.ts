/**
 * Which microbatches each data-parallel replica trains. A pure function of (M, timings) so every
 * replica computes the identical split from the same inputs with no coordinator round trip.
 * The split never changes the result (global microbatch indices, global loss scale), only who
 * computes what, so faster devices can take more work without breaking equivalence with solo.
 */

/** Contiguous [start, end) ranges in replica order; each replica gets ≥ 1, shares ∝ 1/msPerMicrobatch. */
export function allocateMicrobatches(M: number, msPerMb: number[]): Array<[number, number]> {
  const R = msPerMb.length;
  if (M < R) throw new Error(`data mode needs at least one microbatch per device (${M} microbatches, ${R} devices)`);
  const weights = speedWeights(msPerMb);
  const total = weights.reduce((a, b) => a + b, 0);
  const spare = M - R;
  const ideal = weights.map((w) => (spare * w) / total);
  const counts = ideal.map((x) => 1 + Math.floor(x));
  let left = M - counts.reduce((a, b) => a + b, 0);
  // Largest fractional part first; ties to the lower index (sort is stable).
  const order = ideal.map((x, r) => ({ r, frac: x - Math.floor(x) })).sort((a, b) => b.frac - a.frac);
  for (const { r } of order) {
    if (left === 0) break;
    counts[r]++;
    left--;
  }
  let start = 0;
  return counts.map((n) => {
    const range: [number, number] = [start, start + n];
    start += n;
    return range;
  });
}

function speedWeights(msPerMb: number[]): number[] {
  const valid = msPerMb.filter((ms) => Number.isFinite(ms) && ms > 0);
  const fallback = valid.length ? valid.reduce((a, b) => a + b, 0) / valid.length : 1;
  return msPerMb.map((ms) => 1 / (Number.isFinite(ms) && ms > 0 ? ms : fallback));
}
