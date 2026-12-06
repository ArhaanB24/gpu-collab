/**
 * Standalone GPU parity runner: TF.js on real WebGPU (Dawn in Node) vs the CPU reference engine.
 * Runs under tsx because Dawn segfaults inside vitest workers.
 */
import { createLegacyCpuEngine } from "@/lib/train/legacyEngine";
import { createTfEngine } from "@/lib/train/tfjs/tfStageEngine";
import * as tf from "@tensorflow/tfjs";
import { WebGPUBackend } from "@tensorflow/tfjs-backend-webgpu";
import { installTfWebgpu, releaseGpuMemory } from "@/lib/train/tfjs/tfWebgpu";
import { tokensPerStep } from "@/lib/train/config";
import { Corpus } from "@/lib/train/dataset";
import { maxAbsDiff, runPipeline, testConfig } from "./helpers/pipeline";
import { tryNodeGpuDevice } from "./helpers/nodeGpu";

let failed = false;
const report = (ok: boolean, line: string) => {
  failed ||= !ok;
  console.log(`${ok ? "PASS" : "FAIL"} ${line}`);
};

async function parity() {
  const cfg = testConfig();
  const ref = await runPipeline(1, cfg, createLegacyCpuEngine);
  for (const stages of [1, 2, 3, 5]) {
    const gpu = await runPipeline(stages, cfg, (s) => createTfEngine(s, "webgpu"));
    const dl = Math.max(...gpu.losses.map((l, i) => Math.abs(l - ref.losses[i])));
    const dw = maxAbsDiff(ref.weights, gpu.weights);
    report(dl < 1e-3 && dw.diff < 2e-3, `TF.js WebGPU ${stages}-stage vs CPU reference solo: max loss diff ${dl.toExponential(2)}, max weight diff ${dw.diff.toExponential(2)} (${dw.name})`);
  }
}

/** One weight of 1024x4096 = 4,194,304 values: one past the old engine's 65,535-workgroup limit. */
async function noDispatchCeiling() {
  const base = testConfig();
  const cfg = { ...base, microbatchSize: 1, model: { ...base.model, dModel: 1024, layers: [{ type: "mlp" as const, hidden: 4096 }] } };
  const engine = await createTfEngine({ config: cfg, spec: { stage: 0, stages: 1, blockStart: 0, blockEnd: 1 } }, "webgpu");
  const batch = new Corpus(cfg.corpus).sampleBatch(cfg.seed, 0, 0, cfg.microbatchSize, cfg.model.seqLen);
  const { lossSum } = engine.forwardLossBackward(engine.inputIds(batch.ids), batch.targets, 1 / tokensPerStep(cfg));
  const loss = await lossSum;
  engine.optimizerUpdate();
  await engine.sync();
  engine.dispose();
  report(Number.isFinite(loss), `TF.js WebGPU trains a 1024x4096 mlp weight (loss sum ${loss.toFixed(2)})`);
}

/** A finished run's buffers must go back to the driver, not sit in TF.js's pool for the next run. */
async function freesPooledBuffers(device: GPUDevice) {
  const cfg = testConfig();
  const engine = await createTfEngine({ config: cfg, spec: { stage: 0, stages: 1, blockStart: 0, blockEnd: cfg.model.layers.length } }, "webgpu");
  const batch = new Corpus(cfg.corpus).sampleBatch(cfg.seed, 0, 0, cfg.microbatchSize, cfg.model.seqLen);
  await engine.forwardLossBackward(engine.inputIds(batch.ids), batch.targets, 1 / tokensPerStep(cfg)).lossSum;
  engine.dispose();
  const pooledBefore = (tf.backend() as WebGPUBackend).bufferManager.getNumFreeBuffers();
  await releaseGpuMemory(device);
  const pooledAfter = (tf.backend() as WebGPUBackend).bufferManager.getNumFreeBuffers();
  report(pooledBefore > 0 && pooledAfter === 0, `GPU buffers pooled after a run are released (${pooledBefore} -> ${pooledAfter})`);
}

async function main() {
  const device = await tryNodeGpuDevice();
  if (!device) {
    console.log("SKIP: no WebGPU");
    process.exit(0);
  }
  await installTfWebgpu(device);
  await parity();
  await noDispatchCeiling();
  await freesPooledBuffers(device);
  process.exit(failed ? 1 : 0);
}
main().catch((e) => {
  console.error(e);
  process.exit(1);
});
