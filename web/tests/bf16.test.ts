/**
 * bfloat16 halves gradient traffic. Rounding must be deterministic (every replica rounds its own
 * copy the same way) and must keep tiny gradients, which float16 would flush to zero.
 */
import { describe, expect, it } from "vitest";
import { fromBf16Bits, roundToBf16, toBf16Bits } from "@/lib/train/data/bf16";

describe("bfloat16", () => {
  it("keeps values that bf16 represents exactly", () => {
    const x = Float32Array.from([0, -0, 1, -2, 0.5, 3.75, Infinity, -Infinity]);
    const y = Float32Array.from(x);
    roundToBf16(y);
    expect(Array.from(y)).toEqual(Array.from(x));
  });

  it("rounds to nearest even with at most 2^-8 relative error (half a unit in the last place)", () => {
    const x = Float32Array.from([1 + 2 ** -8, 1 + 2 ** -7 + 2 ** -8, Math.PI, -1e-8, 123456.789]);
    const y = Float32Array.from(x);
    roundToBf16(y);
    expect(y[0]).toBe(1); // tie, rounds to even mantissa
    expect(y[1]).toBe(1 + 2 ** -6); // tie from an odd mantissa, rounds up to even
    for (let i = 0; i < x.length; i++) expect(Math.abs(y[i] - x[i]) / Math.abs(x[i])).toBeLessThanOrEqual(2 ** -8);
  });

  it("keeps tiny gradients that float16 would flush to zero", () => {
    const y = Float32Array.from([1e-8, 3e-20]);
    roundToBf16(y);
    expect(y[0]).not.toBe(0);
    expect(y[1]).not.toBe(0);
  });

  it("keeps NaN a NaN", () => {
    const y = Float32Array.from([NaN]);
    roundToBf16(y);
    expect(Number.isNaN(y[0])).toBe(true);
  });

  it("16-bit encoding round-trips rounded values exactly", () => {
    const y = Float32Array.from([1.2345, -6.5e-7, 42, NaN]);
    roundToBf16(y);
    const back = fromBf16Bits(toBf16Bits(y));
    expect(back.slice(0, 3)).toEqual(y.slice(0, 3));
    expect(Number.isNaN(back[3])).toBe(true);
  });
});
