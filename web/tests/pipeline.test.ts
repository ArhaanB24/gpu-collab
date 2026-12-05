import { describe, expect, it } from "vitest";
import { EngineSpec, StageEngine } from "@/lib/train/engine";
import { createLegacyCpuEngine } from "@/lib/train/legacyEngine";
import { createTfEngine } from "@/lib/train/tfjs/tfStageEngine";
import { maxAbsDiff, runPipeline, testConfig } from "./helpers/pipeline";

const ENGINES: Record<string, (s: EngineSpec) => Promise<StageEngine> | StageEngine> = {
  "legacy-cpu": createLegacyCpuEngine,
  "tfjs-cpu": (s) => createTfEngine(s, "cpu"),
};

describe.each(Object.entries(ENGINES))("pipeline equals solo (%s)", (_name, makeEngine) => {
  it("solo trains (loss falls)", async () => {
    const r = await runPipeline(1, testConfig({ steps: 8 }), makeEngine);
    expect(r.losses[7]).toBeLessThan(r.losses[0]);
  });

  for (const stages of [2, 3, 4, 5]) {
    it(`${stages} stages: loss and updated weights match solo`, async () => {
      const cfg = testConfig();
      const solo = await runPipeline(1, cfg, makeEngine);
      const pipe = await runPipeline(stages, cfg, makeEngine);
      expect(pipe.losses.length).toBe(cfg.steps);
      pipe.losses.forEach((l, i) => expect(Math.abs(l - solo.losses[i])).toBeLessThan(1e-4));
      const worst = maxAbsDiff(solo.weights, pipe.weights);
      expect(worst.diff, `worst param ${worst.name}`).toBeLessThan(1e-4);
    });
  }

  it("intermediate stages receive both activations and gradients", async () => {
    const r = await runPipeline(4, testConfig(), makeEngine);
    for (const stage of [1, 2]) {
      const recv = r.events.filter((e) => e.stage === stage && e.kind === "tensor_recv").map((e) => e.data?.type);
      expect(recv).toContain("activation");
      expect(recv).toContain("gradient");
      expect(r.events.some((e) => e.stage === stage && e.kind === "bwd_end")).toBe(true);
    }
  });

  it("overlaps microbatches and bounds queue depth", async () => {
    const r = await runPipeline(3, testConfig({ steps: 1 }), makeEngine);
    const firstFwd = r.events.filter((e) => e.stage === 0 && e.kind === "fwd_start").map((e) => e.mb);
    const lastBwd = r.events.find((e) => e.stage === 0 && e.kind === "bwd_end");
    const startedBefore = r.events.filter((e) => e.stage === 0 && e.kind === "fwd_start" && e.t < lastBwd!.t).length;
    expect(startedBefore).toBeGreaterThan(1);
    expect(firstFwd.length).toBe(6);
    expect(r.maxQueueSeen).toBeLessThanOrEqual(6);
  });

  it("rejects a frame with the wrong shape", async () => {
    await expect(runPipeline(2, testConfig(), makeEngine, { mutate: (h) => ({ ...h, shape: [1, 1] }) })).rejects.toThrow(/rejected frame/);
  });
});

describe("TF.js pipeline vs reference", () => {
  it("tfjs-cpu 3-stage pipeline matches the reference solo run", async () => {
    const cfg = testConfig();
    const ref = await runPipeline(1, cfg, ENGINES["legacy-cpu"]);
    const tf = await runPipeline(3, cfg, ENGINES["tfjs-cpu"]);
    tf.losses.forEach((l, i) => expect(Math.abs(l - ref.losses[i])).toBeLessThan(1e-4));
    const worst = maxAbsDiff(ref.weights, tf.weights);
    expect(worst.diff, `worst param ${worst.name}`).toBeLessThan(1e-4);
  });
});
