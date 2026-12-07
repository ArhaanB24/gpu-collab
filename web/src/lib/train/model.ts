/**
 * One pipeline stage of a residual layer stack (see layers.ts), with hand-written backward passes.
 * Separate from the runtime because this is pure math over the Backend interface and is the
 * part verified by gradient checks; scheduling and networking live in stageRuntime.ts.
 *
 * Backward recomputes the forward pass from the stashed stage input (activation
 * checkpointing), so a stage only holds one small tensor per in-flight microbatch.
 */
import { AdamHyper, Backend, Tensor } from "./backend";
import { classifierOutputs, ModelConfig } from "./config";
import { LayerCache, LayerContext, ParamDef, layerBackward, layerForward, layerParams } from "./layers";
import { fnv1a, gaussianArray } from "./rng";

export interface StageSpec {
  stage: number;
  stages: number;
  /** Layer indices into ModelConfig.layers; the wire format still calls them blocks. */
  blockStart: number;
  /** Exclusive. */
  blockEnd: number;
}

export const isFirst = (s: StageSpec) => s.stage === 0;
export const isLast = (s: StageSpec) => s.stage === s.stages - 1;

interface Caches { embedded?: Tensor; layers: LayerCache[]; lnf?: LN; logits?: Tensor; out: Tensor }
interface LN { y: Tensor; mean: Tensor; rstd: Tensor }

const ADAM = { beta1: 0.9, beta2: 0.999 };

export const layerPrefix = (index: number) => `l${index}.`;

export function paramShapes(c: ModelConfig, spec: StageSpec): Map<string, ParamDef> {
  const d = c.dModel;
  const out = new Map<string, ParamDef>();
  if (c.hiddenWidths) {
    const widths = [d, ...c.hiddenWidths, classifierOutputs(c)];
    widths.slice(1).forEach((width, i) => {
      out.set(`l${i}.linear.w`, { shape: [widths[i], width], kind: "w" });
      out.set(`l${i}.linear.b`, { shape: [width], kind: "b" });
    });
    return out;
  }
  if (isFirst(spec)) {
    out.set("tok_emb", { shape: [c.vocab, d], kind: "w" });
    out.set("pos_emb", { shape: [c.seqLen, d], kind: "w" });
  }
  for (let i = spec.blockStart; i < spec.blockEnd; i++) {
    for (const [name, def] of Object.entries(layerParams(d, c.layers[i]))) out.set(layerPrefix(i) + name, def);
  }
  if (isLast(spec)) {
    out.set("lnf.g", { shape: [d], kind: "g" });
    out.set("lnf.b", { shape: [d], kind: "b" });
    out.set("head.w", { shape: [d, c.vocab], kind: "w" });
  }
  return out;
}

/** Deterministic initial values; shared by every engine so they all start from identical weights. */
export function initialParamValues(cfg: ModelConfig, spec: StageSpec, seed: number): Map<string, { shape: number[]; data: Float32Array }> {
  const out = new Map<string, { shape: number[]; data: Float32Array }>();
  for (const [name, { shape, kind }] of paramShapes(cfg, spec)) {
    const n = shape.reduce((a, b) => a * b, 1);
    let data: Float32Array;
    if (kind === "g") data = new Float32Array(n).fill(1);
    else if (kind === "b") data = new Float32Array(n);
    else {
      const std = kind === "proj" ? cfg.initStd / Math.sqrt(cfg.layers.length) : cfg.initStd;
      data = gaussianArray(n, std, fnv1a(name) ^ seed);
    }
    out.set(name, { shape, data });
  }
  return out;
}

export class StageModel {
  readonly params = new Map<string, Tensor>();
  readonly grads = new Map<string, Tensor>();
  private adamM = new Map<string, Tensor>();
  private adamV = new Map<string, Tensor>();
  private optimizerStep = 0;

  constructor(
    private be: Backend,
    private cfg: ModelConfig,
    readonly spec: StageSpec,
    private opt: { lr: number; eps: number },
    private seed: number,
  ) {
    for (const [name, { shape, data }] of initialParamValues(cfg, spec, seed)) {
      this.params.set(name, be.upload(data, shape));
      this.grads.set(name, be.zeros(shape));
      this.adamM.set(name, be.zeros(shape));
      this.adamV.set(name, be.zeros(shape));
    }
  }

  private p = (n: string) => this.params.get(n)!;
  private g = (n: string) => this.grads.get(n)!;

  private get layerContext(): (B: number, T: number) => LayerContext {
    return (B, T) => ({ be: this.be, param: this.p, grad: this.g, B, T });
  }

  /** `input` is token ids on the first stage, an activation [B*T, D] otherwise. */
  private forwardCaches(input: Tensor, B: number, T: number): Caches {
    const be = this.be;
    let x = isFirst(this.spec) ? be.embed(input, this.p("tok_emb"), this.p("pos_emb"), B, T) : input;
    const embedded = isFirst(this.spec) ? x : undefined;
    const layers: LayerCache[] = [];
    const ctx = this.layerContext(B, T);
    for (let i = this.spec.blockStart; i < this.spec.blockEnd; i++) {
      const cache = layerForward(ctx, layerPrefix(i), this.cfg.layers[i], x);
      layers.push(cache);
      x = cache.out;
    }
    if (!isLast(this.spec)) return { embedded, layers, out: x };
    const [y, mean, rstd] = be.layerNorm(x, this.p("lnf.g"), this.p("lnf.b"));
    const logits = be.matmul(y, this.p("head.w"));
    return { embedded, layers, lnf: { y, mean, rstd }, logits, out: x };
  }

  private backwardCaches(input: Tensor, c: Caches, dTop: Tensor, B: number, T: number): Tensor | null {
    const be = this.be;
    let d = dTop;
    if (c.lnf) {
      be.matmul(c.lnf.y, dTop, { transA: true, accumulateInto: this.g("head.w") });
      const dY = be.matmul(dTop, this.p("head.w"), { transB: true });
      d = be.layerNormBackward(dY, c.out, this.p("lnf.g"), c.lnf.mean, c.lnf.rstd, this.g("lnf.g"), this.g("lnf.b"));
    }
    const ctx = this.layerContext(B, T);
    for (let k = c.layers.length - 1; k >= 0; k--) {
      const index = this.spec.blockStart + k;
      d = layerBackward(ctx, layerPrefix(index), this.cfg.layers[index], c.layers[k], d);
    }
    if (isFirst(this.spec)) {
      be.embedBackward(d, input, this.g("tok_emb"), this.g("pos_emb"), B, T);
      return null;
    }
    return d;
  }

  /** Non-last stage forward: returns the activation to send downstream. */
  forward(input: Tensor, B: number, T: number): Tensor {
    return this.be.scope(() => this.forwardCaches(input, B, T).out);
  }

  /** Non-last stage backward: returns dInput (null on the first stage). Accumulates grads. */
  backward(input: Tensor, dOut: Tensor, B: number, T: number): Tensor | null {
    let result: Tensor | null = null;
    this.be.scope(() => {
      result = this.backwardCaches(input, this.forwardCaches(input, B, T), dOut, B, T);
      return result ? [result] : undefined;
    });
    return result;
  }

  /**
   * Last-stage fused forward + loss + backward for one microbatch. `scale` is
   * 1 / (tokens per optimizer step), which keeps the loss normalisation identical to solo.
   * Returns dInput (null when this is also the first stage) and per-token losses.
   */
  forwardLossBackward(input: Tensor, targets: Tensor, scale: number, B: number, T: number): { dInput: Tensor | null; rowLoss: Tensor } {
    let dInput: Tensor | null = null;
    let rowLoss!: Tensor;
    this.be.scope(() => {
      const c = this.forwardCaches(input, B, T);
      const [dLogits, rl] = this.be.crossEntropy(c.logits!, targets, scale);
      rowLoss = rl;
      dInput = this.backwardCaches(input, c, dLogits, B, T);
      return dInput ? [dInput, rl] : [rl];
    });
    return { dInput, rowLoss };
  }

  resetOptimizer(): void {
    this.optimizerStep = 0;
    for (const t of [...this.adamM.values(), ...this.adamV.values()]) this.be.fillZero(t);
  }

  optimizerUpdate(): void {
    this.optimizerStep++;
    const h: AdamHyper = { lr: this.opt.lr, eps: this.opt.eps, ...ADAM, step: this.optimizerStep };
    for (const [name, p] of this.params) {
      this.be.adam(p, this.g(name), this.adamM.get(name)!, this.adamV.get(name)!, h);
      this.be.fillZero(this.g(name));
    }
  }

  async weights(): Promise<Map<string, Float32Array>> {
    const out = new Map<string, Float32Array>();
    for (const [n, t] of this.params) out.set(n, await this.be.download(t));
    return out;
  }

  async gradients(): Promise<Map<string, Float32Array>> {
    const out = new Map<string, Float32Array>();
    for (const [n, t] of this.grads) out.set(n, await this.be.download(t));
    return out;
  }
}
