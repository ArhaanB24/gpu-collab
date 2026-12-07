/**
 * Model and run configuration shared by the solo reference and every pipeline stage.
 * Separate file because the coordinator, the worker and the tests must all agree on one
 * definition; any drift would make solo-vs-pipeline comparisons meaningless.
 */
/**
 * One residual layer: out = x + f(LayerNorm(x)). Every kind maps [B*T, dModel] to the same
 * shape, so a stage boundary is always one fixed-shape tensor whatever the layers inside are.
 */
export type LayerSpec =
  | { type: "nn.Linear"; bias?: boolean }
  | { type: "dense" }
  | { type: "gelu" }
  | { type: "attention"; heads: number }
  | { type: "mlp"; hidden: number }
  | { type: "conv"; kernel: number };

export type LayerType = LayerSpec["type"];

export const ACTIVATIONS = ["relu", "sigmoid", "tanh", "leaky_relu", "elu", "gelu", "silu", "softplus", "linear", "softmax"] as const;
export type Activation = typeof ACTIVATIONS[number];

export function classifierOutputs(model: ModelConfig) {
  return model.outputActivation === "sigmoid" ? 1 : model.vocab;
}

export interface ModelConfig {
  activations?: Activation[];
  outputActivation?: "softmax" | "sigmoid";
  /** Prepared numeric classification: input width = dModel, output classes = vocab. */
  hiddenWidths?: number[];
  vocab: number;
  dModel: number;
  seqLen: number;
  initStd: number;
  /** Expanded, in execution order. The planner splits this list across stages. */
  layers: LayerSpec[];
}

/** pipeline: layers split across devices; data: every device holds the whole model. */
export type Parallelism = "pipeline" | "data";

export type GradientPrecision = "bf16" | "f32";
export const GRADIENT_PRECISIONS: GradientPrecision[] = ["bf16", "f32"];

export interface RunConfig {
  tokenizer?: import("./bpe").ByteBpe;
  parallelism: Parallelism;
  model: ModelConfig;
  /** Sequences per microbatch. */
  microbatchSize: number;
  /** Microbatches accumulated into one optimizer step. */
  microbatches: number;
  steps: number;
  seed: number;
  lr: number;
  /** Adam epsilon. Verification runs raise it so noise-level gradients (e.g. the analytically
   * zero K-bias gradient) are not amplified by Adam's normalisation. */
  adamEps: number;
  /** Data mode: dtype of exchanged gradients. bf16 halves the traffic; see bf16.ts. */
  gradientPrecision: GradientPrecision;
  /** Data mode: exchange every N steps (weights averaged), 1 = gradients every step. */
  syncEvery: number;
  /** Training text supplied by the host. Every device receives the same text, so only
   * (seed, step, microbatch) is needed to agree on a batch. */
  corpus: string;
}

export const MAX_STAGES = 5;

export function tokensPerStep(c: RunConfig): number {
  return c.microbatches * c.microbatchSize * c.model.seqLen;
}

/** Bytes of one activation/gradient tensor crossing a stage boundary. */
export function boundaryBytes(c: RunConfig): number {
  return c.microbatchSize * c.model.seqLen * c.model.dModel * 4;
}

/**
 * Bytes one device sends to each other device per step, averaged over the run. Gradients go
 * every step (bf16 halves them); with syncEvery > 1, f32 weights go every syncEvery steps.
 */
export function exchangeBytesPerStep(paramCount: number, precision: GradientPrecision, syncEvery: number): number {
  if (syncEvery > 1) return (4 * paramCount) / syncEvery;
  return (precision === "bf16" ? 2 : 4) * paramCount;
}
