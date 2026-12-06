/** The fit probe replaces the parameter cap: it must really exercise a stage, then leave no trace. */
import { describe, expect, it } from "vitest";
import { ProbeGpuErrors, classifyProbeError, estimateBytes, probeStage } from "@/lib/train/fitProbe";
import { createTfEngine } from "@/lib/train/tfjs/tfStageEngine";
import { StageSpec } from "@/lib/train/model";
import { testConfig } from "./helpers/pipeline";

const cfg = testConfig();
const whole: StageSpec = { stage: 0, stages: 1, blockStart: 0, blockEnd: cfg.model.layers.length };

describe("estimateBytes", () => {
  it("grows with the model: doubling the layers roughly doubles the estimate", () => {
    const small = estimateBytes(cfg, whole);
    const big = estimateBytes({ ...cfg, model: { ...cfg.model, layers: [...cfg.model.layers, ...cfg.model.layers] } }, { ...whole, blockEnd: 12 });
    expect(big).toBeGreaterThan(1.6 * small);
  });
});

describe("classifyProbeError", () => {
  it.each([
    ["out of memory", new Error("Failed to allocate buffer: out of memory"), false],
    ["OOM", new Error("OOM when allocating tensor"), false],
    ["size exceeds", new Error("Buffer size exceeds the max buffer size"), false],
    ["uncaptured GPU OOM seen", new Error("something else"), true],
  ])("maps %s to does_not_fit", (_n, err, sawOom) => {
    expect(classifyProbeError(err, sawOom)).toBe("does_not_fit");
  });

  it("keeps other failures as gpu_error", () => {
    expect(classifyProbeError(new Error("shader compilation failed"), false)).toBe("gpu_error");
  });
});

describe("probeStage", () => {
  for (const [name, spec] of [
    ["first of three", { stage: 0, stages: 3, blockStart: 0, blockEnd: 2 }],
    ["middle of three", { stage: 1, stages: 3, blockStart: 2, blockEnd: 4 }],
    ["last of three", { stage: 2, stages: 3, blockStart: 4, blockEnd: 6 }],
  ] as const) {
    it(`${name}: runs one microbatch and leaves gradients zero`, async () => {
      const engine = await createTfEngine({ config: cfg, spec }, "cpu");
      const ms = await probeStage(engine, cfg, spec);
      expect(ms).toBeGreaterThan(0);
      for await (const g of engine.readGradients()) expect(g.every((v) => v === 0)).toBe(true);
      engine.dispose();
    });
  }
});

describe("probe reaches the run's peak memory", () => {
  it("rehearses the optimizer and gradient readback, without changing what training does next", async () => {
    const spec = { stage: 0, stages: 1, blockStart: 0, blockEnd: cfg.model.layers.length };
    const probed = await createTfEngine({ config: cfg, spec }, "cpu");
    const calls: string[] = [];
    const update = probed.optimizerUpdate.bind(probed), read = probed.readGradients.bind(probed);
    probed.optimizerUpdate = () => { calls.push("optimizerUpdate"); update(); };
    probed.readGradients = () => { calls.push("readGradients"); return read(); };
    await probeStage(probed, cfg, spec);
    expect(calls).toEqual(expect.arrayContaining(["optimizerUpdate", "readGradients"]));

    // One real step after the probe must match one real step on a fresh engine bit for bit.
    const fresh = await createTfEngine({ config: cfg, spec }, "cpu");
    for (const e of [probed, fresh]) {
      const rows = cfg.microbatchSize * cfg.model.seqLen;
      const ids = new Uint32Array(rows).map((_, i) => i % cfg.model.vocab);
      const { lossSum } = e.forwardLossBackward(e.inputIds(ids), ids, 0.01);
      await lossSum;
      e.optimizerUpdate();
    }
    const [a, b] = [await probed.weights(), await fresh.weights()];
    for (const [name, w] of a) expect(Array.from(w)).toEqual(Array.from(b.get(name)!));
    probed.dispose();
    fresh.dispose();
  });
});


describe("ProbeGpuErrors", () => {
  it("outside a probe, errors are not captured (they are real GPU failures)", () => {
    expect(new ProbeGpuErrors().capture("anything", false)).toBe(false);
  });

  it("an out-of-memory error and the validation errors that follow it mean does not fit", () => {
    const errs = new ProbeGpuErrors();
    errs.begin();
    expect(errs.capture("Out of memory", true)).toBe(true);
    expect(errs.capture("Buffer is invalid", false)).toBe(true);
    expect(() => errs.end()).toThrow(/out of memory/i);
    expect(classifyProbeError(new Error("x"), errs.sawOom)).toBe("does_not_fit");
  });

  it("a buffer larger than the device allows means does not fit", () => {
    const errs = new ProbeGpuErrors();
    errs.begin();
    errs.capture("Buffer size (5000000000) exceeds the max buffer size limit (4294967296)", false);
    expect(errs.sawOom).toBe(true);
  });

  it("an unrelated error during the probe is raised as a GPU error once the probe ends", () => {
    const errs = new ProbeGpuErrors();
    errs.begin();
    errs.capture("shader compilation failed", false);
    expect(() => errs.end()).toThrow("shader compilation failed");
    expect(errs.sawOom).toBe(false);
  });

  it("a clean probe ends quietly and stops capturing", () => {
    const errs = new ProbeGpuErrors();
    errs.begin();
    expect(() => errs.end()).not.toThrow();
    expect(errs.capture("later", false)).toBe(false);
  });
});
