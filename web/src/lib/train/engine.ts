/**
 * The maths a training runtime needs from an engine, independent of which library does it.
 * Separate from the runtimes so pipeline scheduling (stageRuntime.ts) and data-parallel
 * scheduling (data/) never touch tensors directly, and so the TF.js engine can be checked
 * against the hand-written reference engine through one interface.
 */
import { RunConfig } from "./config";
import { StageSpec } from "./model";

/** Opaque handle to an engine-owned tensor; only the engine that made it may use it. */
export type EngineTensor = { readonly __engineTensor: true };

export interface EngineSpec {
  config: RunConfig;
  spec: StageSpec;
}

export interface StageEngine {
  readonly name: string;
  /** First stage input: token ids, B*T of them. */
  inputIds(ids: Uint32Array): EngineTensor;
  /** Later stage input: an activation of shape [B*T, dModel]. */
  inputActivation(data: Float32Array): EngineTensor;
  /** Non-last stage: returns the activation to send downstream. */
  forward(input: EngineTensor): EngineTensor;
  /** Non-last stage: accumulates parameter gradients; returns dInput, or null on the first stage. */
  backward(input: EngineTensor, dOut: Float32Array): EngineTensor | null;
  /** Last stage: forward + loss + backward. `scale` is 1/tokensPerStep; lossSum is unscaled. */
  forwardLossBackward(input: EngineTensor, targets: Uint32Array, scale: number): { dInput: EngineTensor | null; lossSum: Promise<number> };
  download(t: EngineTensor): Promise<Float32Array>;
  free(t: EngineTensor): void;
  /** Resolves when queued GPU work has finished (honest timing). */
  sync(): Promise<void>;
  /** Adam step, then zero the accumulated gradients. */
  optimizerUpdate(): void;
  /** Discards accumulated gradients without an update (after the fit probe). */
  zeroGradients(): void;
  /** Back to the untrained optimizer (step 0, zero moments), so the probe's rehearsal leaves no trace. */
  resetOptimizer(): void;
  /** Parameters in paramShapes order. */
  weights(): Promise<Map<string, Float32Array>>;
  paramCount(): number;

  // ---- data-parallel exchange (flat order = paramShapes order) ----
  /** Accumulated gradients, one parameter tensor at a time. */
  readGradients(): AsyncGenerator<Float32Array>;
  /** Overwrites accumulated gradients at a global flat offset; may span tensor boundaries. */
  writeGradientSlice(offset: number, data: Float32Array): void;
  /** Weights, then Adam m, then Adam v, one tensor at a time (3 × paramCount values). */
  readState(): AsyncGenerator<Float32Array>;
  writeStateSlice(offset: number, data: Float32Array): void;
  /** Sum of each parameter tensor, paramShapes order: a cheap drift fingerprint. */
  checksum(): Promise<Float32Array>;
  dispose(): void;
}
