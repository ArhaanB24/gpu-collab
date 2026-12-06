/**
 * StageEngine on TensorFlow.js: owns parameters, accumulated gradients and Adam state for one
 * slice of model@1 layers. Used by both pipeline stages and data-parallel replicas (a replica is
 * a "stage 0 of 1"). Backward from a received gradient wraps the stashed input in a temporary
 * trainable variable and differentiates sum(out · dOut), which yields parameter gradients and
 * dInput in one pass while recomputing the forward (same memory behaviour as the reference).
 */
import * as tf from "@tensorflow/tfjs";
import { EngineSpec, EngineTensor, StageEngine } from "../engine";
import { initialParamValues, isFirst } from "../model";
import { FlatWriter, flatEntries } from "./flatLayout";
import { NetContext, lossSum, makeConstants, stageHidden } from "./tfLayers";

const ADAM = { beta1: 0.9, beta2: 0.999 };

const asTensor = (t: EngineTensor) => t as unknown as tf.Tensor;
const asHandle = (t: tf.Tensor) => t as unknown as EngineTensor;

type Slot = "w" | "m" | "v";

class TfStageEngine implements StageEngine {
  readonly name: string;
  private params = new Map<string, tf.Variable>();
  private grads = new Map<string, tf.Variable>();
  private adamM = new Map<string, tf.Variable>();
  private adamV = new Map<string, tf.Variable>();
  private optimizerStep = 0;
  private ctx: NetContext;
  private gradWriter: FlatWriter<string>;
  private stateWriter: FlatWriter<[Slot, string]>;

  constructor(private s: EngineSpec, backend: string) {
    const { config, spec } = s;
    this.name = `tfjs-${backend}`;
    for (const [name, { shape, data }] of initialParamValues(config.model, spec, config.seed)) {
      this.params.set(name, tf.variable(tf.tensor(data, shape), true));
      this.grads.set(name, tf.variable(tf.zeros(shape), false));
      this.adamM.set(name, tf.variable(tf.zeros(shape), false));
      this.adamV.set(name, tf.variable(tf.zeros(shape), false));
    }
    const B = config.microbatchSize, T = config.model.seqLen;
    this.ctx = { cfg: config.model, spec, B, T, param: (n) => this.params.get(n)!, ...makeConstants(B, T) };
    const sizes = [...this.params].map(([key, p]) => ({ key, size: p.size }));
    this.gradWriter = new FlatWriter(flatEntries(sizes), (name, data) => this.assign(this.grads, name, data));
    const total = this.paramCount();
    const state = (["w", "m", "v"] as Slot[]).flatMap((slot, i) =>
      flatEntries(sizes.map(({ key, size }) => ({ key: [slot, key] as [Slot, string], size })), i * total));
    this.stateWriter = new FlatWriter(state, ([slot, name], data) => this.assign(this.slotMap(slot), name, data));
  }

  private get rows() {
    return this.ctx.B * this.ctx.T;
  }

  private slotMap(slot: Slot) {
    return slot === "w" ? this.params : slot === "m" ? this.adamM : this.adamV;
  }

  private assign(map: Map<string, tf.Variable>, name: string, data: Float32Array) {
    const v = map.get(name)!;
    tf.tidy(() => v.assign(tf.tensor(data, v.shape)));
  }

  inputIds = (ids: Uint32Array) => asHandle(tf.tensor1d(Int32Array.from(ids), "int32"));
  inputActivation = (data: Float32Array) => asHandle(tf.tensor2d(data, [this.rows, this.ctx.cfg.dModel]));

  forward(input: EngineTensor): EngineTensor {
    return asHandle(tf.tidy(() => stageHidden(asTensor(input), this.ctx)));
  }

  /** Runs f under autodiff, adds parameter gradients into the accumulators, returns dInput. */
  private differentiate(input: tf.Tensor, f: (x: tf.Tensor) => tf.Scalar): { value: tf.Scalar; dInput: tf.Tensor | null } {
    const xVar = isFirst(this.s.spec) ? null : tf.variable(input, true);
    const vars = [...this.params.values(), ...(xVar ? [xVar] : [])];
    const { value, grads } = tf.variableGrads(() => f(xVar ?? input), vars);
    for (const [name, acc] of this.grads) {
      const g = grads[this.params.get(name)!.name];
      tf.tidy(() => acc.assign(tf.add(acc, g)));
      g.dispose();
    }
    const dInput = xVar ? grads[xVar.name] : null;
    xVar?.dispose();
    return { value, dInput };
  }

  backward(input: EngineTensor, dOut: Float32Array): EngineTensor | null {
    const dOutT = tf.tensor2d(dOut, [this.rows, this.ctx.cfg.dModel]);
    const { value, dInput } = this.differentiate(asTensor(input), (x) => tf.sum(tf.mul(stageHidden(x, this.ctx), dOutT)));
    value.dispose();
    dOutT.dispose();
    return dInput ? asHandle(dInput) : null;
  }

  forwardLossBackward(input: EngineTensor, targets: Uint32Array, scale: number) {
    const t = tf.tensor1d(Int32Array.from(targets), "int32");
    const { value, dInput } = this.differentiate(asTensor(input), (x) => tf.mul(lossSum(stageHidden(x, this.ctx), t as tf.Tensor1D, this.ctx), scale));
    t.dispose();
    const loss = value.data().then((v) => {
      value.dispose();
      return v[0] / scale;
    });
    return { dInput: dInput ? asHandle(dInput) : null, lossSum: loss };
  }

  download = async (t: EngineTensor) => (await asTensor(t).data()) as Float32Array;
  free = (t: EngineTensor) => asTensor(t).dispose();

  async sync(): Promise<void> {
    // Reading any value waits for all work queued before it on the device.
    const probe = tf.zeros([1]);
    await probe.data();
    probe.dispose();
  }

  optimizerUpdate(): void {
    this.optimizerStep++;
    const lr = this.s.config.lr, eps = this.s.config.adamEps, t = this.optimizerStep;
    const bc1 = 1 - ADAM.beta1 ** t, bc2 = 1 - ADAM.beta2 ** t;
    for (const [name, p] of this.params) {
      const g = this.grads.get(name)!, m = this.adamM.get(name)!, v = this.adamV.get(name)!;
      tf.tidy(() => {
        m.assign(tf.add(tf.mul(ADAM.beta1, m), tf.mul(1 - ADAM.beta1, g)));
        v.assign(tf.add(tf.mul(ADAM.beta2, v), tf.mul(1 - ADAM.beta2, tf.square(g))));
        p.assign(tf.sub(p, tf.div(tf.mul(lr, tf.div(m, bc1)), tf.add(tf.sqrt(tf.div(v, bc2)), eps))));
        g.assign(tf.zerosLike(g));
      });
    }
  }

  resetOptimizer(): void {
    this.optimizerStep = 0;
    for (const map of [this.adamM, this.adamV]) for (const v of map.values()) tf.tidy(() => v.assign(tf.zerosLike(v)));
  }

  zeroGradients(): void {
    for (const g of this.grads.values()) tf.tidy(() => g.assign(tf.zerosLike(g)));
  }

  async weights(): Promise<Map<string, Float32Array>> {
    const out = new Map<string, Float32Array>();
    for (const [name, p] of this.params) out.set(name, (await p.data()) as Float32Array);
    return out;
  }

  paramCount = () => [...this.params.values()].reduce((n, p) => n + p.size, 0);

  async *readGradients(): AsyncGenerator<Float32Array> {
    for (const g of this.grads.values()) yield (await g.data()) as Float32Array;
  }

  writeGradientSlice = (offset: number, data: Float32Array) => this.gradWriter.write(offset, data);

  async *readState(): AsyncGenerator<Float32Array> {
    for (const map of [this.params, this.adamM, this.adamV]) {
      for (const t of map.values()) yield (await t.data()) as Float32Array;
    }
  }

  writeStateSlice = (offset: number, data: Float32Array) => this.stateWriter.write(offset, data);

  async checksum(): Promise<Float32Array> {
    const sums = tf.tidy(() => tf.stack([...this.params.values()].map((p) => tf.sum(p))));
    const out = (await sums.data()) as Float32Array;
    sums.dispose();
    return out;
  }

  dispose(): void {
    for (const map of [this.params, this.grads, this.adamM, this.adamV]) for (const v of map.values()) v.dispose();
    this.ctx.causalMask.dispose();
    this.ctx.posIds.dispose();
  }
}

/** `backend` must already be registered ("cpu" always is; "webgpu" via installTfWebgpu). */
export async function createTfEngine(s: EngineSpec, backend: "cpu" | "webgpu"): Promise<StageEngine> {
  if (tf.getBackend() !== backend && !(await tf.setBackend(backend))) throw new Error(`TF.js backend '${backend}' failed to initialise`);
  await tf.ready();
  return new TfStageEngine(s, backend);
}
