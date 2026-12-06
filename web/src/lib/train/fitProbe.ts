/**
 * "Does this model fit on this device?" WebGPU does not report total GPU memory, so no size
 * limit can be computed up front; instead each device allocates its share and trains one real
 * microbatch before the run starts. Separate from the runtimes because both modes use it and the
 * error classification is the same for both.
 */
import { RunConfig, tokensPerStep } from "./config";
import { StageEngine } from "./engine";
import { StageSpec, isLast, paramShapes } from "./model";

const BYTES_PER_PARAM = 16; // weight + gradient + Adam m + Adam v, f32 each
const OOM_PATTERN = /out of memory|\bOOM\b|allocat|exceeds/i;

export type ProbeFailure = "does_not_fit" | "gpu_error";

/** Rough bytes this stage needs on the GPU. For the human-readable message only; the probe decides. */
export function estimateBytes(config: RunConfig, spec: StageSpec): number {
  const params = [...paramShapes(config.model, spec).values()].reduce((n, p) => n + p.shape.reduce((a, b) => a * b, 1), 0);
  const layers = config.model.layers.slice(spec.blockStart, spec.blockEnd);
  const maxHidden = Math.max(0, ...layers.map((l) => (l.type === "mlp" ? l.hidden : 0)));
  const rows = config.microbatchSize * config.model.seqLen;
  const activations = rows * (config.model.dModel * 6 + maxHidden) * 4 * Math.max(1, layers.length);
  return BYTES_PER_PARAM * params + activations;
}

export function classifyProbeError(err: unknown, sawGpuOom: boolean): ProbeFailure {
  const message = err instanceof Error ? err.message : String(err);
  return sawGpuOom || OOM_PATTERN.test(message) ? "does_not_fit" : "gpu_error";
}

/**
 * GPU errors raised while the probe runs. They are held, not reported, because an allocation
 * failure is followed by validation errors from using the failed buffer; reported one by one,
 * the first would mark a healthy GPU as broken before the probe could say "does not fit".
 */
export class ProbeGpuErrors {
  private active = false;
  sawOom = false;
  private first: string | null = null;

  begin(): void {
    this.active = true;
    this.sawOom = false;
    this.first = null;
  }

  /** Returns true when the error was taken (a probe is running). */
  capture(message: string, outOfMemory: boolean): boolean {
    if (!this.active) return false;
    if (outOfMemory || OOM_PATTERN.test(message)) this.sawOom = true;
    else this.first ??= message;
    return true;
  }

  stop(): void {
    this.active = false;
  }

  /** Stops capturing; throws if the probe hit a GPU error. */
  end(): void {
    this.stop();
    if (this.sawOom) throw new Error("GPU out of memory during the fit probe");
    if (this.first) throw new Error(this.first);
  }
}

export function doesNotFitMessage(config: RunConfig, spec: StageSpec, device: string): string {
  const params = [...paramShapes(config.model, spec).values()].reduce((n, p) => n + p.shape.reduce((a, b) => a * b, 1), 0);
  const gb = (estimateBytes(config, spec) / 2 ** 30).toFixed(2);
  return `model (${params.toLocaleString()} params, ~${gb} GB needed on this device) does not fit on ${device || "this GPU"}`;
}

/**
 * Touches the memory a training step needs beyond forward + backward: Adam's temporaries and the
 * readback staging buffers. Adam on zero gradients leaves weights unchanged (m = v = 0, update
 * 0 / eps), and the reset puts the step counter back, so training is unaffected.
 */
export async function rehearseUpdate(engine: StageEngine): Promise<void> {
  engine.zeroGradients();
  for await (const g of engine.readGradients()) void g;
  engine.optimizerUpdate();
  await engine.sync();
  engine.resetOptimizer();
}

/** One forward + backward on zeros with this stage's real shapes, then an update rehearsal. Returns ms. */
export async function probeStage(engine: StageEngine, config: RunConfig, spec: StageSpec): Promise<number> {
  const rows = config.microbatchSize * config.model.seqLen;
  const t0 = performance.now();
  const input = spec.stage === 0 ? engine.inputIds(new Uint32Array(rows)) : engine.inputActivation(new Float32Array(rows * config.model.dModel));
  if (isLast(spec)) {
    const { dInput, lossSum } = engine.forwardLossBackward(input, new Uint32Array(rows), 1 / tokensPerStep(config));
    await lossSum;
    if (dInput) engine.free(dInput);
  } else {
    engine.free(engine.forward(input));
    const dInput = engine.backward(input, new Float32Array(rows * config.model.dModel));
    if (dInput) engine.free(dInput);
  }
  engine.free(input);
  await engine.sync();
  const ms = Math.max(performance.now() - t0, 1e-3);
  await rehearseUpdate(engine);
  return ms;
}
