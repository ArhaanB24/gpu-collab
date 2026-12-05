/** Pure building blocks of data-parallel training: who trains what, the streamed sum, drift checks. */
import { describe, expect, it } from "vitest";
import { allocateMicrobatches } from "@/lib/train/data/allocation";
import { ChunkedSum, chunkBounds } from "@/lib/train/data/chunkedSum";
import { checksumsAgree, firstDisagreeing } from "@/lib/train/data/checksum";
import { gaussianArray, mulberry32 } from "@/lib/train/rng";

describe("allocateMicrobatches", () => {
  it("splits evenly when timings are equal (remainder to lower indices)", () => {
    expect(allocateMicrobatches(7, [5, 5, 5])).toEqual([[0, 3], [3, 5], [5, 7]]);
  });

  it("gives the faster replica more", () => {
    expect(allocateMicrobatches(8, [10, 30])).toEqual([[0, 6], [6, 8]]);
  });

  it("gives every replica at least one", () => {
    expect(allocateMicrobatches(2, [1, 1000])).toEqual([[0, 1], [1, 2]]);
  });

  it("is deterministic for identical inputs", () => {
    const ms = [12.5, 7.25, 30, 9];
    expect(allocateMicrobatches(37, ms)).toEqual(allocateMicrobatches(37, [...ms]));
  });

  it("treats a non-finite or non-positive timing as the mean of the valid ones", () => {
    expect(allocateMicrobatches(6, [10, Number.NaN, 0])).toEqual(allocateMicrobatches(6, [10, 10, 10]));
  });

  it("rejects fewer microbatches than replicas", () => {
    expect(() => allocateMicrobatches(2, [1, 1, 1])).toThrow(/at least one microbatch per device/);
  });
});

describe("chunkBounds", () => {
  it("covers the total exactly with no gaps", () => {
    const b = chunkBounds(10, 4);
    expect(b).toEqual([{ chunk: 0, offset: 0, length: 4 }, { chunk: 1, offset: 4, length: 4 }, { chunk: 2, offset: 8, length: 2 }]);
  });
});

describe("ChunkedSum", () => {
  const R = 3, total = 10, max = 4;
  const parts = Array.from({ length: R }, (_, r) => gaussianArray(total, 1, 100 + r));
  const reference = (() => {
    const out = new Float32Array(total);
    for (let r = 0; r < R; r++) for (let i = 0; i < total; i++) out[i] += parts[r][i];
    return out;
  })();

  it("gives the bit-identical sum whatever order chunks arrive in", () => {
    const rand = mulberry32(5);
    for (let trial = 0; trial < 50; trial++) {
      const sum = new ChunkedSum(total, R, max);
      const arrivals = chunkBounds(total, max).flatMap((b) => Array.from({ length: R }, (_, r) => ({ r, b })));
      arrivals.sort(() => rand() - 0.5);
      const out = new Float32Array(total);
      for (const { r, b } of arrivals) {
        for (const done of sum.add(r, b.chunk, parts[r].subarray(b.offset, b.offset + b.length))) out.set(done.sum, done.offset);
      }
      expect(sum.done).toBe(true);
      expect(Buffer.from(out.buffer).equals(Buffer.from(reference.buffer))).toBe(true);
    }
  });

  it("releases buffered peer chunks once a chunk completes", () => {
    const sum = new ChunkedSum(total, R, max);
    sum.add(1, 0, parts[1].subarray(0, 4));
    expect(sum.pendingChunks).toBe(1);
    sum.add(0, 0, parts[0].subarray(0, 4));
    sum.add(2, 0, parts[2].subarray(0, 4));
    expect(sum.pendingChunks).toBe(0);
  });

  it("rejects a duplicate chunk from the same replica", () => {
    const sum = new ChunkedSum(total, R, max);
    sum.add(0, 0, parts[0].subarray(0, 4));
    expect(() => sum.add(0, 0, parts[0].subarray(0, 4))).toThrow(/duplicate/);
  });
});

describe("checksums", () => {
  it("agree within rel 1e-4 and disagree beyond it", () => {
    expect(checksumsAgree(Float32Array.of(100), Float32Array.of(100.009))).toBe(true);
    expect(checksumsAgree(Float32Array.of(100), Float32Array.of(100.02))).toBe(false);
  });

  it("use an absolute floor near zero", () => {
    expect(checksumsAgree(Float32Array.of(0), Float32Array.of(5e-5))).toBe(true);
  });

  it("disagree when lengths differ", () => {
    expect(checksumsAgree(Float32Array.of(1, 2), Float32Array.of(1))).toBe(false);
  });

  it("firstDisagreeing names the first replica that differs from replica 0", () => {
    const a = Float32Array.of(1, 2), bad = Float32Array.of(1, 3);
    expect(firstDisagreeing([a, a, a])).toBeNull();
    expect(firstDisagreeing([a, a, bad, bad])).toBe(2);
  });
});
