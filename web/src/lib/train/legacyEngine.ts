/**
 * The hand-written reference engine (StageModel over the CPU backend) behind the StageEngine
 * interface. Kept only as ground truth for equivalence tests now that training runs on TF.js:
 * its maths is small enough to verify by finite differences, so the TF.js engine is checked
 * against it rather than against itself.
 */
import { CpuBackend } from "./cpuBackend";
import { Tensor } from "./backend";
import { EngineSpec, EngineTensor, StageEngine } from "./engine";
import { StageModel } from "./model";

const asTensor = (t: EngineTensor) => t as unknown as Tensor;
const asHandle = (t: Tensor) => t as unknown as EngineTensor;

function unsupported(): never {
  throw new Error("the reference engine does not implement data-parallel exchange");
}

export function createLegacyCpuEngine({ config, spec }: EngineSpec): StageEngine {
  const be = new CpuBackend();
  const model = new StageModel(be, config.model, spec, { lr: config.lr, eps: config.adamEps }, config.seed);
  const B = config.microbatchSize, T = config.model.seqLen;
  const actShape = [B * T, config.model.dModel];

  return {
    name: "reference-cpu",
    inputIds: (ids) => asHandle(be.uploadIds(ids)),
    inputActivation: (data) => asHandle(be.upload(data, actShape)),
    forward: (input) => asHandle(model.forward(asTensor(input), B, T)),
    backward(input, dOut) {
      const d = be.upload(dOut, actShape);
      const dIn = model.backward(asTensor(input), d, B, T);
      be.free(d);
      return dIn ? asHandle(dIn) : null;
    },
    forwardLossBackward(input, targets, scale) {
      const t = be.uploadIds(targets);
      const { dInput, rowLoss } = model.forwardLossBackward(asTensor(input), t, scale, B, T);
      be.free(t);
      const lossSum = be.download(rowLoss).then((rows) => {
        be.free(rowLoss);
        return rows.reduce((a, b) => a + b, 0);
      });
      return { dInput: dInput ? asHandle(dInput) : null, lossSum };
    },
    download: (t) => be.download(asTensor(t)),
    free: (t) => be.free(asTensor(t)),
    sync: () => be.sync(),
    optimizerUpdate: () => model.optimizerUpdate(),
    resetOptimizer: () => model.resetOptimizer(),
    zeroGradients: () => model.grads.forEach((g) => be.fillZero(g)),
    weights: () => model.weights(),
    paramCount: () => [...model.params.values()].reduce((n, t) => n + t.size, 0),
    async *readGradients() {
      for (const g of (await model.gradients()).values()) yield g;
    },
    writeGradientSlice: unsupported,
    readState: unsupported,
    writeStateSlice: unsupported,
    checksum: unsupported,
    dispose: () => be.dispose(),
  };
}
