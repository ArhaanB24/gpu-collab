/** The TF.js engine must compute exactly what the hand-written reference engine computes. */
import { describe, expect, it } from "vitest";
import { EngineSpec, StageEngine } from "@/lib/train/engine";
import { createLegacyCpuEngine } from "@/lib/train/legacyEngine";
import { createTfEngine } from "@/lib/train/tfjs/tfStageEngine";
import { Corpus } from "@/lib/train/dataset";
import { gaussianArray } from "@/lib/train/rng";
import { tokensPerStep } from "@/lib/train/config";
import { testConfig } from "./helpers/pipeline";

const cfg = testConfig();
cfg.model.layers.push({ type: "nn.Linear" }, { type: "dense" }, { type: "gelu" });
const B = cfg.microbatchSize, T = cfg.model.seqLen, D = cfg.model.dModel;
const solo: EngineSpec = { config: cfg, spec: { stage: 0, stages: 1, blockStart: 0, blockEnd: cfg.model.layers.length } };
const middle: EngineSpec = { config: cfg, spec: { stage: 1, stages: 3, blockStart: 2, blockEnd: 4 } };
const batch = new Corpus(cfg.corpus).sampleBatch(cfg.seed, 0, 0, B, T);
const scale = 1 / tokensPerStep(cfg);

const maxRel = (a: Float32Array, b: Float32Array) => {
  let worst = 0;
  const norm = Math.max(1e-6, ...Array.from(b, Math.abs));
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]) / norm);
  return worst;
};

async function collect(gen: AsyncGenerator<Float32Array>): Promise<Float32Array[]> {
  const out: Float32Array[] = [];
  for await (const x of gen) out.push(x);
  return out;
}

async function soloStep(e: StageEngine) {
  const { lossSum } = e.forwardLossBackward(e.inputIds(batch.ids), batch.targets, scale);
  return lossSum;
}

async function legacyGrads(e: StageEngine): Promise<Float32Array[]> {
  return collect(e.readGradients());
}

describe("TF.js stage engine vs reference engine", () => {
  it("solo: forward loss sum matches", async () => {
    const [tf, ref] = [await createTfEngine(solo, "cpu"), createLegacyCpuEngine(solo)];
    const [a, b] = [await soloStep(tf), await soloStep(ref)];
    expect(Math.abs(a - b) / Math.abs(b)).toBeLessThan(1e-5);
    tf.dispose();
  });

  it("solo: every gradient matches", async () => {
    const [tf, ref] = [await createTfEngine(solo, "cpu"), createLegacyCpuEngine(solo)];
    await soloStep(tf);
    await soloStep(ref);
    const [ga, gb] = [await collect(tf.readGradients()), await legacyGrads(ref)];
    expect(ga.length).toBe(gb.length);
    ga.forEach((g, i) => expect(maxRel(g, gb[i])).toBeLessThan(1e-5));
    tf.dispose();
  });

  it("solo: loss and weights after 3 Adam steps match", async () => {
    const [tf, ref] = [await createTfEngine(solo, "cpu"), createLegacyCpuEngine(solo)];
    let la = 0, lb = 0;
    for (let s = 0; s < 3; s++) {
      la = await soloStep(tf);
      lb = await soloStep(ref);
      tf.optimizerUpdate();
      ref.optimizerUpdate();
    }
    expect(Math.abs(la - lb) / Math.abs(lb)).toBeLessThan(1e-4);
    const [wa, wb] = [await tf.weights(), await ref.weights()];
    for (const [name, w] of wb) expect(maxRel(wa.get(name)!, w), name).toBeLessThan(1e-4);
    tf.dispose();
  });

  it("middle stage: backward returns dInput and parameter gradients that match", async () => {
    const [tf, ref] = [await createTfEngine(middle, "cpu"), createLegacyCpuEngine(middle)];
    const x = gaussianArray(B * T * D, 1, 11), dOut = gaussianArray(B * T * D, 0.1, 12);
    const da = await tf.download(tf.backward(tf.inputActivation(x), dOut)!);
    const db = await ref.download(ref.backward(ref.inputActivation(x), dOut)!);
    expect(maxRel(da, db)).toBeLessThan(1e-5);
    const [ga, gb] = [await collect(tf.readGradients()), await legacyGrads(ref)];
    ga.forEach((g, i) => expect(maxRel(g, gb[i])).toBeLessThan(1e-5));
    tf.dispose();
  });

  it("middle stage: forward output matches", async () => {
    const [tf, ref] = [await createTfEngine(middle, "cpu"), createLegacyCpuEngine(middle)];
    const x = gaussianArray(B * T * D, 1, 13);
    const ya = await tf.download(tf.forward(tf.inputActivation(x)));
    const yb = await ref.download(ref.forward(ref.inputActivation(x)));
    expect(maxRel(ya, yb)).toBeLessThan(1e-5);
    tf.dispose();
  });

  it("writeGradientSlice across a tensor boundary lands in both tensors", async () => {
    const tf = await createTfEngine(solo, "cpu");
    const sizes = (await collect(tf.readGradients())).map((g) => g.length);
    const at = sizes[0] - 2;
    tf.writeGradientSlice(0, new Float32Array(at));
    tf.writeGradientSlice(at, Float32Array.from([1, 2, 3, 4]));
    tf.writeGradientSlice(at + 4, new Float32Array(sizes[1] - 2));
    const [g0, g1] = await collect(tf.readGradients());
    expect(Array.from(g0.slice(-2))).toEqual([1, 2]);
    expect(Array.from(g1.slice(0, 2))).toEqual([3, 4]);
    tf.dispose();
  });

  it("readState then writeStateSlice round-trips weights and Adam state exactly", async () => {
    const a = await createTfEngine(solo, "cpu");
    await soloStep(a);
    a.optimizerUpdate();
    const b = await createTfEngine(solo, "cpu");
    let offset = 0;
    for await (const part of a.readState()) {
      b.writeStateSlice(offset, part);
      offset += part.length;
    }
    expect(offset).toBe(3 * a.paramCount());
    const [sa, sb] = [await collect(a.readState()), await collect(b.readState())];
    sa.forEach((x, i) => expect(Array.from(sb[i])).toEqual(Array.from(x)));
    a.dispose();
    b.dispose();
  });

  it("zeroGradients clears accumulated gradients", async () => {
    const tf = await createTfEngine(solo, "cpu");
    await soloStep(tf);
    tf.zeroGradients();
    for (const g of await collect(tf.readGradients())) expect(g.every((v) => v === 0)).toBe(true);
    tf.dispose();
  });

  it("checksum has one entry per parameter tensor", async () => {
    const tf = await createTfEngine(solo, "cpu");
    const tensors = (await tf.weights()).size;
    expect((await tf.checksum()).length).toBe(tensors);
    tf.dispose();
  });
});

describe("classifier hidden activations", () => {
  it("differentiates every supported activation on negative and positive inputs", async () => {
    const tf = await import("@tensorflow/tfjs");
    const { activate } = await import("@/lib/train/tfjs/tfLayers");
    const { ACTIVATIONS } = await import("@/lib/train/config");
    await tf.setBackend("cpu");
    for (const activation of ACTIVATIONS) {
      tf.tidy(() => {
        const x = tf.tensor2d([[-1, 0.6]]);
        const weights = tf.tensor2d([[0.3, 1.2]]);
        const objective = (v: typeof x) => tf.sum(tf.mul(activate(v, activation), weights));
        const grad = tf.grad(v => objective(v as typeof x))(x).dataSync();
        for (let j = 0; j < grad.length; j++) {
          const delta = tf.tensor2d([j === 0 ? [0.001, 0] : [0, 0.001]]);
          const numerical = (objective(tf.add(x, delta)).dataSync()[0] - objective(tf.sub(x, delta)).dataSync()[0]) / 0.002;
          expect(grad[j], activation).toBeCloseTo(numerical, 3);
        }
      });
    }
  });
});
