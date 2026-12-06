/**
 * Drift detection between replicas. Each replica applies the identical summed gradient, but GPU
 * Adam may differ in the last bit across vendors, so fingerprints (one sum per parameter tensor)
 * are compared with a tolerance: float noise passes, real divergence triggers a resync.
 */
const REL_TOLERANCE = 1e-4;

/** Relative on large values, absolute (1e-4) near zero, where relative error is meaningless. */
export function checksumsAgree(a: Float32Array, b: Float32Array, rel = REL_TOLERANCE): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    const scale = Math.max(Math.abs(a[i]), Math.abs(b[i]), 1);
    if (!(Math.abs(a[i] - b[i]) <= rel * scale)) return false;
  }
  return true;
}

/** Index of the first replica whose checksum disagrees with replica 0's, or null if all agree. */
export function firstDisagreeing(all: Float32Array[]): number | null {
  for (let r = 1; r < all.length; r++) if (!checksumsAgree(all[0], all[r])) return r;
  return null;
}
