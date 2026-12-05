/**
 * Data parallelism must be invisible in the result: R replicas train exactly what one device
 * trains, keep bit-identical weights, recover from drift, and never hang when a peer goes away.
 */
import { describe, expect, it } from "vitest";
import { createTfEngine } from "@/lib/train/tfjs/tfStageEngine";
import { ExchangeHeader, makeExchangeMsgId } from "@/lib/protocol/frames";
import { maxAbsDiff, runPipeline, testConfig } from "./helpers/pipeline";
import { runDataParallel } from "./helpers/dataParallel";
import { PeerFrameError } from "@/lib/train/data/dataParallelRuntime";

const cfg = testConfig({ parallelism: "data", microbatches: 6, steps: 3 });

const identical = (a: Map<string, Float32Array>, b: Map<string, Float32Array>) =>
  [...a].every(([name, x]) => Buffer.from(x.buffer, x.byteOffset, x.byteLength).equals(Buffer.from(b.get(name)!.buffer, b.get(name)!.byteOffset, b.get(name)!.byteLength)));

describe("data-parallel runtime", () => {
  for (const R of [2, 3, 4, 5]) {
    it(`R=${R}: loss and every weight match R=1, and all replicas are bit-identical`, async () => {
      const solo = await runDataParallel(1, cfg);
      const multi = await runDataParallel(R, cfg, { jitterMs: 3 });
      expect(multi.errors).toEqual([]);
      expect(multi.finished).toBe(R);
      multi.losses.forEach((l, i) => expect(Math.abs(l - solo.losses[i])).toBeLessThan(1e-4));
      const worst = maxAbsDiff(solo.weights[0], multi.weights[0]);
      expect(worst.diff, `worst param ${worst.name}`).toBeLessThan(1e-4);
      for (let r = 1; r < R; r++) expect(identical(multi.weights[0], multi.weights[r]), `replica ${r}`).toBe(true);
    });
  }

  it("uneven timings change who trains what but not the result", async () => {
    const solo = await runDataParallel(1, cfg);
    const uneven = await runDataParallel(2, cfg, { clockScale: [1, 3] });
    expect(uneven.errors).toEqual([]);
    const last = uneven.stats.filter((s) => s.step === 2);
    const share = (r: number) => last.find((s) => s.stage === r)!;
    expect(share(0).mbEnd - share(0).mbStart).toBeGreaterThan(share(1).mbEnd - share(1).mbStart);
    expect(maxAbsDiff(solo.weights[0], uneven.weights[0]).diff).toBeLessThan(1e-4);
  });

  it("mixed routes (0-1 direct, the rest relay) match R=1", async () => {
    const solo = await runDataParallel(1, cfg);
    const mixed = await runDataParallel(3, cfg, { route: (a, b) => (a === 0 && b === 1 ? "direct" : "relay") });
    expect(mixed.errors).toEqual([]);
    expect(maxAbsDiff(solo.weights[0], mixed.weights[0]).diff).toBeLessThan(1e-4);
    expect(identical(mixed.weights[0], mixed.weights[2])).toBe(true);
  });

  it("queues a fast peer's next-step gradient instead of rejecting it", async () => {
    // Replica 2 hears step-0 gradients late, so peers finish step 0 and send step 1 first.
    const r = await runDataParallel(3, cfg, { delayMs: (h, to) => (to === 2 && h.step === 0 && h.type === "param_grad" ? 150 : 0) });
    expect(r.errors).toEqual([]);
    expect(r.events.some((e) => e.device === "dev2" && e.kind === "queue")).toBe(true);
  });

  it("fails the run on a frame two steps ahead", async () => {
    const ahead = (h: ExchangeHeader) => ({ ...h, step: 2, msgId: makeExchangeMsgId(h.runId, 2, h.type, h.srcStage, h.chunk) });
    const r = await runDataParallel(2, cfg, { mutate: (h, to) => (to === 1 && h.step === 0 && h.chunk === 0 ? ahead(h) : h) });
    expect(r.errors.map((e) => e.message).join()).toMatch(/ahead/);
  });

  it("resyncs a drifted replica from replica 0 and finishes with matching checksums", async () => {
    let perturbed = false;
    const r = await runDataParallel(3, cfg, {
      checksumInterval: 2,
      afterStep: async (replica, step, { engines }) => {
        if (replica !== 2 || step !== 0 || perturbed) return;
        perturbed = true;
        const first = (await engines[2].readState().next()).value as Float32Array;
        engines[2].writeStateSlice(0, first.map((v) => v + 0.5));
      },
    });
    expect(r.errors).toEqual([]);
    expect(r.finished).toBe(3);
    expect(r.stats.some((s) => s.resyncs > 0)).toBe(true);
    expect(identical(r.weights[0], r.weights[2])).toBe(true);
  });

  it("fails with divergence when drift survives the final resync", async () => {
    const r = await runDataParallel(2, cfg, {
      afterStep: async (replica, step, { engines }) => {
        if (replica !== 1 || step !== cfg.steps - 1) return;
        // Corrupt the weights again whenever replica 1 adopts a resync, by poisoning its engine.
        const original = engines[1].writeStateSlice.bind(engines[1]);
        engines[1].writeStateSlice = (offset, data) => original(offset, data.map((v) => v + 1));
        const first = (await engines[1].readState().next()).value as Float32Array;
        original(0, first.map((v) => v + 1));
      },
    });
    expect(r.errors.map((e) => e.message).join()).toMatch(/divergence/);
  });

  it("a peer leaving mid-run stops everyone without hanging", async () => {
    const r = await runDataParallel(3, cfg, {
      afterStep: (replica, step, { runtimes }) => {
        if (replica === 1 && step === 0) for (const rt of runtimes) rt.stop("replica 1 disconnected");
      },
    });
    expect(r.finished).toBeLessThan(3);
    expect(r.errors).toEqual([]);
  });

  it("probe reports a positive time and leaves no gradient behind (R=1 equals the pipeline solo run)", async () => {
    const data = await runDataParallel(1, cfg);
    const pipe = await runPipeline(1, cfg, (s) => createTfEngine(s, "cpu"));
    expect(maxAbsDiff(pipe.weights, data.weights[0]).diff).toBeLessThan(1e-6);
    const probe = data.events.find((e) => e.msg === "fit probe passed");
    expect(Number(probe?.durMs)).toBeGreaterThan(0);
  });

  it("a run whose loss becomes NaN fails as diverged, not as a bad frame from a peer", async () => {
    const r = await runDataParallel(2, { ...cfg, lr: 1e30 });
    expect(r.errors.length).toBeGreaterThan(0);
    for (const e of r.errors) expect(e.message).toMatch(/diverged/);
  });

  it("a rejected frame names the replica that sent it", async () => {
    const ahead = (h: ExchangeHeader): ExchangeHeader => ({ ...h, step: h.step + 2, msgId: makeExchangeMsgId(h.runId, h.step + 2, h.type, h.srcStage, h.chunk) });
    const r = await runDataParallel(2, cfg, { mutate: (h, to) => (to === 1 && h.step === 0 && h.chunk === 0 ? ahead(h) : h) });
    const rejected = r.errors.find((e) => e.message.includes("ahead"));
    expect(rejected).toBeInstanceOf(PeerFrameError);
    expect((rejected as PeerFrameError).peer).toBe(0);
  });
});

describe("faster exchange", () => {
  const sent = (r: { stats: { step: number; stage: number; bytesSent: number }[] }, replica: number) =>
    r.stats.filter((s) => s.stage === replica).map((s) => s.bytesSent);

  it("bf16 gradients: half the bytes, replicas still bit-identical, loss close to float32", async () => {
    const exact = await runDataParallel(3, cfg);
    const half = await runDataParallel(3, { ...cfg, gradientPrecision: "bf16" }, { jitterMs: 3 });
    expect(half.errors).toEqual([]);
    expect(identical(half.weights[0], half.weights[1]) && identical(half.weights[0], half.weights[2])).toBe(true);
    expect(sent(half, 1)[0] * 2).toBe(sent(exact, 1)[0]);
    for (let i = 0; i < exact.losses.length; i++) expect(Math.abs(half.losses[i] - exact.losses[i])).toBeLessThan(1e-2 * exact.losses[i]);
  });

  it("bf16 changes nothing for a single device (nothing is sent, so nothing is rounded)", async () => {
    const exact = await runDataParallel(1, cfg);
    const half = await runDataParallel(1, { ...cfg, gradientPrecision: "bf16" });
    expect(identical(exact.weights[0], half.weights[0])).toBe(true);
  });

  it("syncEvery 2: exchanges only on every 2nd step and the last, and ends with identical weights", async () => {
    const r = await runDataParallel(3, { ...cfg, steps: 5, syncEvery: 2 }, { jitterMs: 3, clockScale: [1, 2, 3] });
    expect(r.errors).toEqual([]);
    expect(r.finished).toBe(3);
    expect(identical(r.weights[0], r.weights[1]) && identical(r.weights[0], r.weights[2])).toBe(true);
    expect(sent(r, 0).map((b) => b > 0)).toEqual([false, true, false, true, true]);
  });

  it("syncEvery for a single device equals plain training", async () => {
    const plain = await runDataParallel(1, { ...cfg, steps: 4 });
    const local = await runDataParallel(1, { ...cfg, steps: 4, syncEvery: 2 });
    expect(identical(plain.weights[0], local.weights[0])).toBe(true);
  });

  it("syncEvery still trains: loss falls over the run", async () => {
    const r = await runDataParallel(2, { ...cfg, steps: 8, syncEvery: 4 });
    expect(r.losses.at(-1)!).toBeLessThan(r.losses[0]);
  });
});

