/**
 * WebGPU implementation of Backend using the WGSL kernels in wgsl.ts.
 * Separate from the kernels because this file owns the dangerous part: buffer lifetime.
 *
 * Commands are recorded into one encoder and submitted on flush (download/sync/upload).
 * Freed buffers are returned to the pool only after the next submit, so a recycled buffer can
 * never be overwritten while recorded-but-unsubmitted commands still read it.
 */
import { AdamHyper, Backend, MatmulOpts, ScopedBackend, Tensor, numel } from "./backend";
import * as K from "./wgsl";

class GpuTensor implements Tensor {
  constructor(
    readonly shape: readonly number[],
    readonly buffer: GPUBuffer,
    readonly bytes: number,
    readonly isIds = false,
  ) {}
  get size() {
    return this.bytes / 4;
  }
}

const storageUsage = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const WG = 64;
const MAX_WORKGROUPS = 65535;
const g = (t: Tensor) => (t as GpuTensor).buffer;

type ParamValue = number | { f: number };

export interface GpuCaps {
  vendor: string;
  architecture: string;
  description: string;
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
  maxComputeWorkgroupStorageSize: number;
  features: string[];
}

export async function requestGpu(gpu: GPU): Promise<{ device: GPUDevice; caps: GpuCaps }> {
  const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("no WebGPU adapter available");
  const info = adapter.info;
  // A fallback adapter is a software rasteriser on the CPU (e.g. when the GPU is blocklisted);
  // accepting it would report "GPU ready" while training ran orders of magnitude slower on the CPU.
  if (info?.isFallbackAdapter) throw new Error("only a software (CPU) WebGPU adapter is available; enable hardware acceleration or update GPU drivers");
  // Defaults cap a single buffer at 128 MB; big models need whatever the hardware allows.
  const device = await adapter.requestDevice({
    requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
  });
  return {
    device,
    caps: {
      vendor: info?.vendor ?? "",
      architecture: info?.architecture ?? "",
      description: info?.description ?? "",
      maxBufferSize: device.limits.maxBufferSize,
      maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      maxComputeWorkgroupStorageSize: device.limits.maxComputeWorkgroupStorageSize,
      features: [...device.features],
    },
  };
}

export class WebGpuBackend extends ScopedBackend implements Backend {
  readonly name = "webgpu";
  private pipelines = new Map<string, GPUComputePipeline>();
  private pool = new Map<number, GPUBuffer[]>();
  private pendingFree: GPUBuffer[] = [];
  private pendingUniforms: GPUBuffer[] = [];
  private encoder: GPUCommandEncoder | null = null;

  private constructor(private device: GPUDevice) {
    super();
  }

  /** Compiles every kernel up front so shader errors surface at init, not mid-training. */
  static async create(device: GPUDevice): Promise<WebGpuBackend> {
    const be = new WebGpuBackend(device);
    const sources: Record<string, string> = {
      matmul: K.MATMUL, addBias: K.ADD_BIAS, addInPlace: K.ADD_IN_PLACE, add: K.ADD, colSum: K.COL_SUM_ACC,
      ln: K.LAYERNORM, lnBwdDx: K.LAYERNORM_BWD_DX, lnBwdParams: K.LAYERNORM_BWD_PARAMS,
      gelu: K.GELU, geluBwd: K.GELU_BWD, att: K.ATTENTION, attBwdQ: K.ATTENTION_BWD_Q, attBwdKV: K.ATTENTION_BWD_KV,
      conv: K.CONV, convBwdDx: K.CONV_BWD_DX, convBwdDw: K.CONV_BWD_DW,
      embed: K.EMBED, embedBwd: K.EMBED_BWD, ce: K.CROSS_ENTROPY, adam: K.ADAM,
    };
    // Sync pipeline creation: Dawn's Node bindings segfault on createComputePipelineAsync, and
    // compilation messages are checked explicitly so shader errors still surface at init.
    for (const [name, code] of Object.entries(sources)) {
      const module = device.createShaderModule({ code, label: name });
      const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === "error");
      if (errors.length) throw new Error(`WGSL ${name}: ${errors.map((e) => `${e.lineNum}: ${e.message}`).join("; ")}`);
      be.pipelines.set(name, device.createComputePipeline({ label: name, layout: "auto", compute: { module, entryPoint: "main" } }));
    }
    return be;
  }

  // ---- memory -------------------------------------------------------------------------

  private acquire(bytes: number): GPUBuffer {
    const padded = Math.max(16, Math.ceil(bytes / 4) * 4);
    return this.pool.get(padded)?.pop() ?? this.device.createBuffer({ size: padded, usage: storageUsage() });
  }

  private make(shape: number[], isIds = false): GpuTensor {
    const t = new GpuTensor(shape, this.acquire(numel(shape) * 4), numel(shape) * 4, isIds);
    this.track(t);
    return t;
  }

  protected release(t: Tensor): void {
    this.pendingFree.push((t as GpuTensor).buffer);
  }

  dispose(): void {
    this.flush();
    for (const list of this.pool.values()) for (const b of list) b.destroy();
    for (const b of this.pendingFree) b.destroy();
    this.pool.clear();
    this.pendingFree = [];
  }

  // ---- command plumbing ---------------------------------------------------------------

  private flush(): void {
    if (this.encoder) {
      this.device.queue.submit([this.encoder.finish()]);
      this.encoder = null;
    }
    for (const b of this.pendingFree) {
      const list = this.pool.get(b.size) ?? [];
      list.push(b);
      this.pool.set(b.size, list);
    }
    this.pendingFree = [];
    if (this.pendingUniforms.length) {
      const done = this.pendingUniforms;
      this.pendingUniforms = [];
      void this.device.queue.onSubmittedWorkDone().then(() => done.forEach((b) => b.destroy()));
    }
  }

  async sync(): Promise<void> {
    this.flush();
    await this.device.queue.onSubmittedWorkDone();
  }

  private uniform(values: ParamValue[]): GPUBuffer {
    const size = Math.max(16, Math.ceil(values.length / 4) * 16);
    const buf = this.device.createBuffer({ size, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true });
    const view = new DataView(buf.getMappedRange());
    values.forEach((v, i) => (typeof v === "number" ? view.setUint32(i * 4, v, true) : view.setFloat32(i * 4, v.f, true)));
    buf.unmap();
    this.pendingUniforms.push(buf);
    return buf;
  }

  private dispatch(name: string, buffers: GPUBuffer[], params: ParamValue[], x: number, y = 1): void {
    if (x > MAX_WORKGROUPS || y > MAX_WORKGROUPS) throw new Error(`dispatch too large for ${name}: ${x}x${y}`);
    const pipeline = this.pipelines.get(name)!;
    const entries = [...buffers, this.uniform(params)].map((buffer, binding) => ({ binding, resource: { buffer } }));
    const group = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
    this.encoder ??= this.device.createCommandEncoder();
    const pass = this.encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(x, y);
    pass.end();
  }

  private linear(name: string, buffers: GPUBuffer[], total: number, extra: ParamValue[] = []): void {
    this.dispatch(name, buffers, [total, ...extra], Math.ceil(total / WG));
  }

  // ---- transfers ----------------------------------------------------------------------

  zeros(shape: number[]): Tensor {
    const t = this.make(shape);
    this.fillZero(t);
    return t;
  }

  upload(data: Float32Array, shape: number[]): Tensor {
    const t = this.make(shape);
    this.flush();
    this.device.queue.writeBuffer(t.buffer, 0, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
    return t;
  }

  uploadIds(ids: Uint32Array): Tensor {
    const t = this.make([ids.length], true);
    this.flush();
    this.device.queue.writeBuffer(t.buffer, 0, ids.buffer as ArrayBuffer, ids.byteOffset, ids.byteLength);
    return t;
  }

  async download(t: Tensor): Promise<Float32Array> {
    const src = t as GpuTensor;
    const staging = this.device.createBuffer({ size: src.buffer.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.encoder ??= this.device.createCommandEncoder();
    this.encoder.copyBufferToBuffer(src.buffer, 0, staging, 0, src.buffer.size);
    this.flush();
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(staging.getMappedRange().slice(0, src.bytes));
    staging.unmap();
    staging.destroy();
    return out;
  }

  fillZero(t: Tensor): void {
    this.encoder ??= this.device.createCommandEncoder();
    this.encoder.clearBuffer(g(t));
  }

  // ---- ops ----------------------------------------------------------------------------

  matmul(a: Tensor, b: Tensor, o: MatmulOpts = {}): Tensor {
    const [ar, ac] = a.shape;
    const [br, bc] = b.shape;
    const m = o.transA ? ac : ar;
    const k = o.transA ? ar : ac;
    const n = o.transB ? br : bc;
    if (k !== (o.transB ? bc : br)) throw new Error(`matmul shape mismatch ${a.shape} x ${b.shape}`);
    const out = o.accumulateInto ?? this.make([m, n]);
    const [sa0, sa1] = o.transA ? [1, ac] : [ac, 1];
    const [sb0, sb1] = o.transB ? [1, bc] : [bc, 1];
    this.dispatch("matmul", [g(a), g(b), g(out)], [m, n, k, sa0, sa1, sb0, sb1, o.accumulateInto ? 1 : 0], Math.ceil(n / 16), Math.ceil(m / 16));
    return out;
  }

  addBiasInPlace(x: Tensor, bias: Tensor): Tensor {
    this.linear("addBias", [g(x), g(bias)], x.size, [bias.shape[0]]);
    return x;
  }

  colSumAccumulate(dy: Tensor, into: Tensor): void {
    const n = into.shape[0];
    this.dispatch("colSum", [g(dy), g(into)], [dy.size / n, n], Math.ceil(n / WG));
  }

  add(a: Tensor, b: Tensor): Tensor {
    const out = this.make([...a.shape]);
    this.linear("add", [g(a), g(b), g(out)], a.size);
    return out;
  }

  addInPlace(acc: Tensor, x: Tensor): Tensor {
    this.linear("addInPlace", [g(acc), g(x)], acc.size);
    return acc;
  }

  layerNorm(x: Tensor, gamma: Tensor, beta: Tensor): [Tensor, Tensor, Tensor] {
    const [rows, d] = x.shape;
    const y = this.make([rows, d]), mean = this.make([rows]), rstd = this.make([rows]);
    this.dispatch("ln", [g(x), g(gamma), g(beta), g(y), g(mean), g(rstd)], [rows, d], Math.ceil(rows / WG));
    return [y, mean, rstd];
  }

  layerNormBackward(dy: Tensor, x: Tensor, gamma: Tensor, mean: Tensor, rstd: Tensor, dGamma: Tensor, dBeta: Tensor): Tensor {
    const [rows, d] = x.shape;
    const dx = this.make([rows, d]);
    this.dispatch("lnBwdDx", [g(dy), g(x), g(gamma), g(mean), g(rstd), g(dx)], [rows, d], Math.ceil(rows / WG));
    this.dispatch("lnBwdParams", [g(dy), g(x), g(mean), g(rstd), g(dGamma), g(dBeta)], [rows, d], Math.ceil(d / WG));
    return dx;
  }

  gelu(x: Tensor): Tensor {
    const out = this.make([...x.shape]);
    this.linear("gelu", [g(x), g(out)], x.size);
    return out;
  }

  geluBackward(dy: Tensor, x: Tensor): Tensor {
    const out = this.make([...x.shape]);
    this.linear("geluBwd", [g(dy), g(x), g(out)], x.size);
    return out;
  }

  private attentionParams(B: number, T: number, H: number, D: number): ParamValue[] {
    const hd = D / H;
    if (T > K.MAX_T || hd > K.MAX_HD) throw new Error(`attention limits exceeded: T=${T} (max ${K.MAX_T}), head dim=${hd} (max ${K.MAX_HD})`);
    return [B, T, H, hd, D, { f: 1 / Math.sqrt(hd) }];
  }

  attention(qkv: Tensor, B: number, T: number, H: number): [Tensor, Tensor] {
    const D = qkv.shape[1] / 3;
    const out = this.make([B * T, D]), lse = this.make([B * H * T]);
    this.dispatch("att", [g(qkv), g(out), g(lse)], this.attentionParams(B, T, H, D), Math.ceil((B * H * T) / WG));
    return [out, lse];
  }

  attentionBackward(dout: Tensor, qkv: Tensor, out: Tensor, lse: Tensor, B: number, T: number, H: number): Tensor {
    const D = qkv.shape[1] / 3;
    const dqkv = this.make([B * T, 3 * D]);
    const params = this.attentionParams(B, T, H, D);
    const groups = Math.ceil((B * H * T) / WG);
    this.dispatch("attBwdQ", [g(qkv), g(dout), g(out), g(lse), g(dqkv)], params, groups);
    this.dispatch("attBwdKV", [g(qkv), g(dout), g(out), g(lse), g(dqkv)], params, groups);
    return dqkv;
  }

  causalConv(x: Tensor, w: Tensor, B: number, T: number): Tensor {
    const [rows, d] = x.shape;
    const out = this.make([rows, d]);
    this.linear("conv", [g(x), g(w), g(out)], rows * d, [d, T, w.shape[1]]);
    return out;
  }

  causalConvBackward(dy: Tensor, x: Tensor, w: Tensor, dW: Tensor, B: number, T: number): Tensor {
    const [rows, d] = x.shape, k = w.shape[1];
    const dx = this.make([rows, d]);
    this.linear("convBwdDx", [g(dy), g(w), g(dx)], rows * d, [d, T, k]);
    this.dispatch("convBwdDw", [g(dy), g(x), g(dW)], [rows, d, T, k], Math.ceil((d * k) / WG));
    return dx;
  }

  embed(ids: Tensor, tok: Tensor, pos: Tensor, B: number, T: number): Tensor {
    const d = tok.shape[1];
    const out = this.make([B * T, d]);
    this.linear("embed", [g(ids), g(tok), g(pos), g(out)], B * T * d, [d, T]);
    return out;
  }

  embedBackward(dx: Tensor, ids: Tensor, dTok: Tensor, dPos: Tensor, B: number, T: number): void {
    const d = dTok.shape[1], V = dTok.shape[0];
    this.dispatch("embedBwd", [g(ids), g(dx), g(dTok), g(dPos)], [B * T, d, T, V], Math.ceil(((V + T) * d) / WG));
  }

  crossEntropy(logits: Tensor, targets: Tensor, scale: number): [Tensor, Tensor] {
    const [rows, v] = logits.shape;
    const dl = this.make([rows, v]), rowLoss = this.make([rows]);
    this.dispatch("ce", [g(logits), g(targets), g(dl), g(rowLoss)], [rows, v, { f: scale }], Math.ceil(rows / WG));
    return [dl, rowLoss];
  }

  adam(p: Tensor, grad: Tensor, m: Tensor, v: Tensor, h: AdamHyper): void {
    const bc1 = 1 - h.beta1 ** h.step, bc2 = 1 - h.beta2 ** h.step;
    this.dispatch("adam", [g(p), g(grad), g(m), g(v)], [p.size, { f: h.lr }, { f: h.beta1 }, { f: h.beta2 }, { f: h.eps }, { f: bc1 }, { f: bc2 }], Math.ceil(p.size / WG));
  }
}
