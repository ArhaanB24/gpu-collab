/**
 * Tensor-op interface implemented twice: a CPU reference (tests, ground truth) and WebGPU
 * (WGSL kernels). Separated from the model so the exact same transformer/backward code runs
 * on both, which makes GPU-vs-CPU parity a statement about kernels only.
 */
export interface Tensor {
  readonly shape: readonly number[];
  readonly size: number;
}

export interface AdamHyper {
  lr: number;
  beta1: number;
  beta2: number;
  eps: number;
  /** 1-based optimizer step, used for bias correction. */
  step: number;
}

export interface MatmulOpts {
  transA?: boolean;
  transB?: boolean;
  /** When given, result is added into this tensor instead of allocating one. */
  accumulateInto?: Tensor;
}

export interface Backend {
  readonly name: string;
  zeros(shape: number[]): Tensor;
  upload(data: Float32Array, shape: number[]): Tensor;
  uploadIds(ids: Uint32Array): Tensor;
  download(t: Tensor): Promise<Float32Array>;
  /** Resolves when all queued work has finished (used for honest compute timing). */
  sync(): Promise<void>;
  /** Frees every tensor allocated inside fn except the returned ones. */
  scope<T extends Tensor | Tensor[] | void>(fn: () => T): T;
  free(t: Tensor): void;
  dispose(): void;

  matmul(a: Tensor, b: Tensor, opts?: MatmulOpts): Tensor;
  addBiasInPlace(x: Tensor, bias: Tensor): Tensor;
  colSumAccumulate(dy: Tensor, into: Tensor): void;
  add(a: Tensor, b: Tensor): Tensor;
  addInPlace(acc: Tensor, x: Tensor): Tensor;
  /** Returns [y, mean, rstd]. */
  layerNorm(x: Tensor, gamma: Tensor, beta: Tensor): [Tensor, Tensor, Tensor];
  /** Returns dx; accumulates dGamma/dBeta. */
  layerNormBackward(dy: Tensor, x: Tensor, gamma: Tensor, mean: Tensor, rstd: Tensor, dGamma: Tensor, dBeta: Tensor): Tensor;
  gelu(x: Tensor): Tensor;
  geluBackward(dy: Tensor, x: Tensor): Tensor;
  /** qkv is [B*T, 3D]; returns [out [B*T, D], lse [B*H*T]]. */
  attention(qkv: Tensor, B: number, T: number, H: number): [Tensor, Tensor];
  attentionBackward(dout: Tensor, qkv: Tensor, out: Tensor, lse: Tensor, B: number, T: number, H: number): Tensor;
  /** Causal depthwise 1-D convolution over time: x [B*T, D], w [D, K]; y[t] = sum_j w[:,j] * x[t-j]. */
  causalConv(x: Tensor, w: Tensor, B: number, T: number): Tensor;
  /** Returns dx; accumulates dW. The bias gradient is colSumAccumulate, as for every other layer. */
  causalConvBackward(dy: Tensor, x: Tensor, w: Tensor, dW: Tensor, B: number, T: number): Tensor;
  embed(ids: Tensor, tok: Tensor, pos: Tensor, B: number, T: number): Tensor;
  embedBackward(dx: Tensor, ids: Tensor, dTok: Tensor, dPos: Tensor, B: number, T: number): void;
  /** Returns [dlogits, rowLoss]; dlogits is already multiplied by `scale`. */
  crossEntropy(logits: Tensor, targets: Tensor, scale: number): [Tensor, Tensor];
  adam(p: Tensor, g: Tensor, m: Tensor, v: Tensor, h: AdamHyper): void;
  fillZero(t: Tensor): void;
}

/** Shared scope bookkeeping for both backends. */
export abstract class ScopedBackend {
  private stack: Set<Tensor>[] = [];

  protected track(t: Tensor): void {
    this.stack[this.stack.length - 1]?.add(t);
  }

  protected abstract release(t: Tensor): void;

  scope<T extends Tensor | Tensor[] | void>(fn: () => T): T {
    const mine = new Set<Tensor>();
    this.stack.push(mine);
    let result: T;
    try {
      result = fn();
    } finally {
      this.stack.pop();
    }
    const keep = new Set<Tensor>(result == null ? [] : Array.isArray(result) ? result : [result as Tensor]);
    const parent = this.stack[this.stack.length - 1];
    for (const t of mine) {
      if (!keep.has(t)) this.release(t);
      else parent?.add(t);
    }
    return result;
  }

  free(t: Tensor): void {
    for (const s of this.stack) s.delete(t);
    this.release(t);
  }
}

export function numel(shape: readonly number[]): number {
  return shape.reduce((a, b) => a * b, 1);
}
