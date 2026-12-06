/**
 * bfloat16 rounding for gradient exchange: the top 16 bits of a float32, rounded to nearest even.
 * bfloat16 rather than float16 because it keeps float32's exponent range: gradients scaled by
 * 1 / tokens-per-step are often around 1e-8, which float16 would flush to zero.
 * Separate from the codec so the runtime can round its own copy with exactly the same function.
 */

const QUIET_NAN_BIT = 0x0040_0000;

function roundedBits(bits: number): number {
  if ((bits & 0x7fff_ffff) > 0x7f80_0000) return ((bits | QUIET_NAN_BIT) >>> 16) & 0xffff;
  return ((bits + 0x7fff + ((bits >>> 16) & 1)) >>> 16) & 0xffff;
}

/** Rounds every value to the nearest bfloat16, in place. */
export function roundToBf16(data: Float32Array): void {
  const u = new Uint32Array(data.buffer, data.byteOffset, data.length);
  for (let i = 0; i < u.length; i++) u[i] = roundedBits(u[i]) << 16;
}

export function toBf16Bits(data: Float32Array): Uint16Array {
  const u = new Uint32Array(data.buffer, data.byteOffset, data.length);
  const out = new Uint16Array(data.length);
  for (let i = 0; i < u.length; i++) out[i] = roundedBits(u[i]);
  return out;
}

export function fromBf16Bits(bits: Uint16Array): Float32Array {
  const u = new Uint32Array(bits.length);
  for (let i = 0; i < bits.length; i++) u[i] = bits[i] << 16;
  return new Float32Array(u.buffer);
}
