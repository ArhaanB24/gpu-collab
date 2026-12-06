import { describe, expect, it } from "vitest";
import { LayerSpec } from "@/lib/train/config";
import { CpuBackend } from "@/lib/train/cpuBackend";
import { StageModel } from "@/lib/train/model";
import { Corpus } from "@/lib/train/dataset";
import { testConfig } from "./helpers/pipeline";

/** Finite-difference check: proves the hand-written backward matches the forward. */
describe("backward pass", () => {
  it("matches finite differences on a full model", async () => {
    const layers: LayerSpec[] = [{ type: "attention", heads: 2 }, { type: "mlp", hidden: 32 }, { type: "conv", kernel: 3 }];
    const cfg = testConfig({ model: { ...testConfig().model, layers, dModel: 16, seqLen: 8 } });
    const be = new CpuBackend();
    const model = new StageModel(be, cfg.model, { stage: 0, stages: 1, blockStart: 0, blockEnd: 3 }, { lr: 0, eps: 1 }, 1);
    const B = 2, T = 8;
    const batch = new Corpus(cfg.corpus).sampleBatch(1, 0, 0, B, T);
    const ids = be.uploadIds(batch.ids), targets = be.uploadIds(batch.targets);
    const scale = 1 / (B * T);

    const loss = async () => {
      const { rowLoss } = model.forwardLossBackward(ids, targets, scale, B, T);
      return (await be.download(rowLoss)).reduce((a, b) => a + b, 0) * scale;
    };
    await loss();
    const analytic = await model.gradients();
    const names = ["tok_emb", "pos_emb", "l0.qkv.w", "l0.proj.w", "l0.ln.g", "l0.qkv.b", "l1.fc1.w", "l1.fc2.w", "l1.ln.b", "l2.conv.w", "l2.conv.b", "l2.ln.g", "lnf.g", "head.w"];
    const h = 1e-2;
    let checked = 0;
    for (const name of names) {
      const t = model.params.get(name)!;
      const data = await be.download(t);
      // largest analytic entries give the most informative comparison
      const g = analytic.get(name)!;
      const order = [...g.keys()].sort((a, b) => Math.abs(g[b]) - Math.abs(g[a])).slice(0, 3);
      for (const i of order) {
        const orig = data[i];
        const bump = async (d: number) => {
          const copy = Float32Array.from(data);
          copy[i] = orig + d;
          model.params.get(name)!.constructor; // keep reference semantics explicit
          (t as unknown as { data: Float32Array }).data.set(copy);
          for (const gt of model.grads.values()) be.fillZero(gt);
          return loss();
        };
        const numeric = ((await bump(h)) - (await bump(-h))) / (2 * h);
        (t as unknown as { data: Float32Array }).data.set(data);
        const denom = Math.max(Math.abs(numeric), Math.abs(g[i]), 1e-4);
        expect(Math.abs(numeric - g[i]) / denom, `${name}[${i}] analytic=${g[i]} numeric=${numeric}`).toBeLessThan(0.05);
        checked++;
      }
    }
    expect(checked).toBeGreaterThan(20);
  });
});
