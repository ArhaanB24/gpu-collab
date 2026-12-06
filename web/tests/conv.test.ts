import { describe, expect, it } from "vitest";
import { CpuBackend } from "@/lib/train/cpuBackend";

describe("causal conv", () => {
  it("matches a hand-computed value and never reads the future", async () => {
    const be = new CpuBackend();
    const B = 1, T = 4, D = 1, K = 2;
    const w = be.upload(Float32Array.from([2, 10]), [D, K]); // y[t] = 2*x[t] + 10*x[t-1]
    const run = async (xs: number[]) => Array.from(await be.download(be.causalConv(be.upload(Float32Array.from(xs), [B * T, D]), w, B, T)));
    expect(await run([1, 2, 3, 4])).toEqual([2, 14, 26, 38]);
    const changedFuture = await run([1, 2, 99, 99]);
    expect(changedFuture.slice(0, 2)).toEqual([2, 14]);
  });

  it("does not leak across sequences in a batch", async () => {
    const be = new CpuBackend();
    const B = 2, T = 2, D = 1, K = 2;
    const w = be.upload(Float32Array.from([1, 1]), [D, K]);
    const y = Array.from(await be.download(be.causalConv(be.upload(Float32Array.from([1, 2, 30, 40]), [B * T, D]), w, B, T)));
    expect(y).toEqual([1, 3, 30, 70]); // row 2 (first step of sequence 2) must not add row 1
  });
});
