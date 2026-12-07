/**
 * Parses the host's `model.json` plus training text into a RunConfig. Separate from config.ts
 * because it is the user-facing boundary: it must give line-of-sight error messages, while the
 * coordinator (server/app/room.py RunCfg) stays the authoritative validator with the same bounds.
 * The file is only ever parsed as data, never executed.
 */
import { ACTIVATIONS, Activation, GRADIENT_PRECISIONS, GradientPrecision, LayerSpec, Parallelism, RunConfig } from "./config";
import { ClassificationRows } from "./classifier";
import { prepareBpe } from "./bpe";
import LIMITS from "./limits.json";

export const MODEL_FORMAT = "gpu-collab/model@1";
export const MAX_MODEL_FILE_BYTES = 16 * 1024;
export const MAX_LAYERS = LIMITS.maxLayers;
const PARALLELISMS: Parallelism[] = ["pipeline", "data"];

interface Bound { min: number; max: number; integer: boolean }
const int = ([min, max]: number[]): Bound => ({ min, max, integer: true });
const real = (min: number, max: number): Bound => ({ min, max, integer: false });

const MODEL_BOUNDS = {
  dModel: int(LIMITS.dModel),
  seqLen: int(LIMITS.seqLen),
  initStd: real(Number.MIN_VALUE, 1),
};
const LAYER_BOUNDS: Record<LayerSpec["type"], Record<string, Bound>> = {
  attention: { heads: int(LIMITS.layers.attention.heads) },
  mlp: { hidden: int(LIMITS.layers.mlp.hidden) },
  dense: {},
  gelu: {},
  "nn.Linear": {},
  conv: { kernel: int(LIMITS.layers.conv.kernel) },
};

/** Microbatch caps depend on the mode: data mode allows big steps to amortise the gradient exchange. */
function trainingBounds(mode: Parallelism): Record<string, Bound> {
  const caps = LIMITS.training[mode];
  return {
    microbatchSize: int(caps.microbatchSize),
    microbatches: int(caps.microbatches),
    steps: int(LIMITS.training.steps),
    seed: int([0, 2 ** 31]),
    lr: real(Number.MIN_VALUE, 1),
    adamEps: real(Number.MIN_VALUE, 1),
  };
}

export type ParseResult = { ok: true; config: RunConfig } | { ok: false; errors: string[] };

/** Copy-paste starting point shown in the "how to define your model" dialog. */
export const EXAMPLE_MODEL_JSON = JSON.stringify(
  {
    format: MODEL_FORMAT,
    model: {
      dModel: 128,
      seqLen: 64,
      initStd: 0.02,
      layers: [{ repeat: 6, layers: [{ type: "attention", heads: 4 }, { type: "mlp", hidden: 512 }] }],
    },
    training: { parallelism: "data", microbatchSize: 2, microbatches: 8, steps: 20, seed: 1234, lr: 0.003, adamEps: 1e-8 },
  },
  null,
  2,
);

function readSection(raw: unknown, name: string, bounds: Record<string, Bound>, errors: string[], extraKeys: string[] = []): Record<string, number> {
  const values: Record<string, number> = {};
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    errors.push(`"${name}" must be an object`);
    return values;
  }
  const section = raw as Record<string, unknown>;
  for (const key of Object.keys(section)) {
    if (!(key in bounds) && !extraKeys.includes(key)) errors.push(`${name}.${key} is not a known setting`);
  }
  for (const [key, b] of Object.entries(bounds)) {
    const v = section[key];
    if (typeof v !== "number" || !Number.isFinite(v)) errors.push(`${name}.${key} is required and must be a number`);
    else if (b.integer && !Number.isInteger(v)) errors.push(`${name}.${key} must be a whole number`);
    else if (v < b.min || v > b.max) errors.push(`${name}.${key} must be between ${b.min === Number.MIN_VALUE ? "0 (exclusive)" : b.min} and ${b.max}`);
    else values[key] = v;
  }
  return values;
}

function validateCorpus(corpus: string, seqLen: number | undefined, errors: string[]): number {
  const chars = new Set(corpus).size;
  if (chars < 2) errors.push("training text needs at least 2 distinct characters");
  if (chars > LIMITS.vocab[1]) errors.push(`training text has ${chars} distinct characters; the limit is ${LIMITS.vocab[1]}`);
  if (seqLen !== undefined && corpus.length < seqLen + 2) errors.push(`training text must be at least seqLen + 2 (${seqLen + 2}) characters`);
  return chars;
}

function parseLayer(raw: unknown, path: string, dModel: number | undefined, errors: string[]): LayerSpec | null {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    errors.push(`${path} must be an object`);
    return null;
  }
  const type = (raw as Record<string, unknown>).type;
  if (typeof type !== "string" || !Object.hasOwn(LAYER_BOUNDS, type)) {
    errors.push(`${path}.type must be one of: ${Object.keys(LAYER_BOUNDS).join(", ")}`);
    return null;
  }
  const kind = type as LayerSpec["type"];
  const before = errors.length;
  const { type: _type, ...rest } = raw as Record<string, unknown>;
  if (kind === "nn.Linear") {
    readSection(rest, path, {}, errors, ["bias"]);
    if (rest.bias !== undefined && typeof rest.bias !== "boolean") errors.push(`${path}.bias must be a boolean`);
    return typeof rest.bias === "boolean" ? { type: kind, bias: rest.bias } : { type: kind };
  }
  const values = readSection(rest, path, LAYER_BOUNDS[kind], errors);
  if (errors.length > before) return null;
  if (kind === "attention") {
    if (dModel !== undefined && dModel % values.heads !== 0) errors.push(`${path}.heads must divide model.dModel (${dModel})`);
    return { type: "attention", heads: values.heads };
  }
  if (kind === "mlp") return { type: "mlp", hidden: values.hidden };
  if (kind === "dense" || kind === "gelu") return { type: kind };
  return { type: "conv", kernel: values.kernel };
}

/** Expands `{ repeat, layers }` groups (one level) into the flat execution-order list. */
function parseLayers(raw: unknown, dModel: number | undefined, errors: string[]): LayerSpec[] {
  if (!Array.isArray(raw) || raw.length === 0) {
    errors.push("model.layers must be a non-empty list");
    return [];
  }
  const out: LayerSpec[] = [];
  raw.forEach((entry, i) => {
    const path = `model.layers[${i}]`;
    const group = typeof entry === "object" && entry !== null && "repeat" in entry;
    if (!group) {
      const layer = parseLayer(entry, path, dModel, errors);
      if (layer) out.push(layer);
      return;
    }
    const { repeat, layers, ...extra } = entry as Record<string, unknown>;
    for (const key of Object.keys(extra)) errors.push(`${path}.${key} is not a known setting`);
    if (typeof repeat !== "number" || !Number.isInteger(repeat) || repeat < 1 || repeat > MAX_LAYERS) {
      errors.push(`${path}.repeat must be a whole number from 1 to ${MAX_LAYERS}`);
      return;
    }
    if (!Array.isArray(layers) || layers.length === 0) {
      errors.push(`${path}.layers must be a non-empty list`);
      return;
    }
    const unit = layers.map((l, j) => parseLayer(l, `${path}.layers[${j}]`, dModel, errors));
    if (unit.some((l) => l === null)) return;
    for (let k = 0; k < repeat; k++) out.push(...(unit as LayerSpec[]));
  });
  if (out.length > MAX_LAYERS) errors.push(`the model has ${out.length} layers after expanding repeats; the limit is ${MAX_LAYERS}`);
  return out;
}

function readParallelism(raw: unknown, errors: string[]): Parallelism {
  const value = typeof raw === "object" && raw !== null ? (raw as Record<string, unknown>).parallelism : undefined;
  if (value === undefined) return "pipeline";
  if (PARALLELISMS.includes(value as Parallelism)) return value as Parallelism;
  errors.push(`training.parallelism must be one of: ${PARALLELISMS.join(", ")}`);
  return "pipeline";
}

/** Optional data-mode keys. Defaults favour speed for precision (bf16) but not for training behaviour (syncEvery 1). */
function readExchangeOptions(raw: unknown, mode: Parallelism, errors: string[]): { gradientPrecision: GradientPrecision; syncEvery: number } {
  const t = typeof raw === "object" && raw !== null ? (raw as Record<string, unknown>) : {};
  const gradientPrecision = (t.gradientPrecision ?? "bf16") as GradientPrecision;
  if (!GRADIENT_PRECISIONS.includes(gradientPrecision)) errors.push(`training.gradientPrecision must be one of: ${GRADIENT_PRECISIONS.join(", ")}`);
  const syncEvery = t.syncEvery ?? 1;
  const [lo, hi] = LIMITS.training.data.syncEvery;
  if (typeof syncEvery !== "number" || !Number.isInteger(syncEvery) || syncEvery < lo || syncEvery > hi) errors.push(`training.syncEvery must be between ${lo} and ${hi}`);
  else if (mode === "pipeline" && syncEvery !== 1) errors.push("training.syncEvery only applies to data parallelism; remove it or set it to 1");
  return { gradientPrecision, syncEvery: syncEvery as number };
}

/** Pipeline activations cross the network unchunked, so one boundary tensor must fit in one frame. */
function checkBoundary(microbatchSize: number, seqLen: number, dModel: number, errors: string[]) {
  const bytes = microbatchSize * seqLen * dModel * 4;
  if (bytes > LIMITS.maxBoundaryBytes) {
    errors.push(`in pipeline mode one stage boundary is ${(bytes / 2 ** 20).toFixed(1)} MB; the limit is ${LIMITS.maxBoundaryBytes / 2 ** 20} MB — lower microbatchSize or seqLen, or use data parallelism`);
  }
}

export function parseRunFile(modelJson: string, corpus: string): ParseResult {
  if (new TextEncoder().encode(modelJson).byteLength > MAX_MODEL_FILE_BYTES) {
    return { ok: false, errors: [`model.json is larger than ${MAX_MODEL_FILE_BYTES.toLocaleString()} bytes`] };
  }
  const errors: string[] = [];
  let doc: unknown;
  try {
    doc = JSON.parse(modelJson);
  } catch (e) {
    return { ok: false, errors: [`model.json is not valid JSON: ${(e as Error).message}`] };
  }
  if (typeof doc !== "object" || doc === null || Array.isArray(doc)) return { ok: false, errors: ["model.json must contain a JSON object"] };
  const top = doc as Record<string, unknown>;
  if (top.format === "gpu-collab/classifier@1") {
    for (const key of Object.keys(top)) if (!["format", "model", "training"].includes(key)) errors.push(`Unknown classifier key: ${key}`);
    const m = readSection(top.model, "model", { inputs: int([1, 8192]), classes: int([2, 512]), initStd: MODEL_BOUNDS.initStd }, errors, ["hidden", "activations", "outputActivation"]);
    const hidden = (top.model as {hidden?: unknown} | null)?.hidden;
    if (!Array.isArray(hidden) || hidden.length >= MAX_LAYERS || !hidden.every(v => Number.isInteger(v) && v >= 1 && v <= 32768)) {
      errors.push("model.hidden must list up to 255 hidden widths from 1 to 32768");
    }
    const classifier = top.model as Record<string, unknown> | null;
    const selection = classifier?.activations === undefined ? "relu" : classifier.activations;
    const allowed = (v: unknown): v is Activation => ACTIVATIONS.includes(v as Activation);
    const widths = Array.isArray(hidden) ? hidden : [];
    const activations = Array.isArray(selection) ? selection : widths.map(() => selection);
    if ((!Array.isArray(selection) && !allowed(selection)) || activations.length !== widths.length || !activations.every(allowed)) {
      errors.push(`model.activations needs one activation name or one per hidden layer: ${ACTIVATIONS.join(", ")}`);
    }
    const outputActivation = classifier?.outputActivation === undefined ? "softmax" : classifier.outputActivation;
    if (outputActivation !== "softmax" && outputActivation !== "sigmoid") errors.push("model.outputActivation must be softmax or sigmoid");
    if (outputActivation === "sigmoid" && m.classes !== 2) errors.push("A sigmoid output requires two classes (labels 0 and 1)");
    const t = readSection(top.training, "training", trainingBounds("data"), errors, ["parallelism", "gradientPrecision", "syncEvery"]);
    const mode = (top.training as {parallelism?: unknown} | null)?.parallelism;
    if (mode !== undefined && mode !== "data") errors.push("Classification supports data parallelism");
    const exchange = readExchangeOptions(top.training, "data", errors);
    if (errors.length) return { ok: false, errors };
    try { new ClassificationRows(corpus, m.inputs, m.classes); }
    catch (e) { return { ok: false, errors: [(e as Error).message] }; }
    return { ok: true, config: {
      model: { activations, outputActivation: outputActivation as "sigmoid" | "softmax", hiddenWidths: hidden as number[], vocab: m.classes, dModel: m.inputs, seqLen: 1, initStd: m.initStd, layers: [] },
      parallelism: "data", corpus, microbatchSize: t.microbatchSize, microbatches: t.microbatches,
      steps: t.steps, seed: t.seed, lr: t.lr, adamEps: t.adamEps, ...exchange,
    } };
  }
  if (top.format !== MODEL_FORMAT) errors.push(`"format" must be "${MODEL_FORMAT}"`);
  for (const key of Object.keys(top)) {
    if (!["format", "model", "training", "tokenizer"].includes(key)) errors.push(`${key} is not a known top-level key`);
  }
  const model = readSection(top.model, "model", MODEL_BOUNDS, errors, ["layers"]);
  const rawLayers = typeof top.model === "object" && top.model !== null ? (top.model as Record<string, unknown>).layers : undefined;
  const layers = parseLayers(rawLayers, model.dModel, errors);
  const parallelism = readParallelism(top.training, errors);
  const training = readSection(top.training, "training", trainingBounds(parallelism), errors, ["parallelism", "gradientPrecision", "syncEvery"]);
  const exchange = readExchangeOptions(top.training, parallelism, errors);
  let bpe;
  if (top.tokenizer !== undefined) {
    const options = top.tokenizer as Record<string, unknown> | null;
    const target = options?.vocabSize ?? 512;
    if (options?.type !== "bpe" || Object.keys(options).some(k => !["type", "vocabSize"].includes(k)) ||
        typeof target !== "number" || !Number.isInteger(target) || target < 256 || target > 512) {
      errors.push("tokenizer must specify type bpe and an optional integer vocabSize from 256 to 512");
    } else {
      bpe = prepareBpe(corpus, target);
      if (bpe.encoded.length < model.seqLen + 2) errors.push("BPE corpus needs at least seqLen + 2 encoded tokens");
    }
  }
  const vocab = bpe ? 256 + bpe.tokenizer.merges.length : validateCorpus(corpus, model.seqLen, errors);
  if (!errors.length && parallelism === "pipeline") checkBoundary(training.microbatchSize, model.seqLen, model.dModel, errors);
  if (errors.length) return { ok: false, errors };
  const built = { vocab, dModel: model.dModel, seqLen: model.seqLen, initStd: model.initStd, layers };
  return {
    ok: true,
    config: {
      parallelism,
      model: built,
      microbatchSize: training.microbatchSize,
      microbatches: training.microbatches,
      steps: training.steps,
      seed: training.seed,
      lr: training.lr,
      adamEps: training.adamEps,
      ...exchange,
      ...(bpe ? { tokenizer: bpe.tokenizer } : {}),
      corpus: bpe?.encoded ?? corpus,
    },
  };
}

/** Lobby choices that override the file's training keys. */
export type TrainingOverrides = Partial<{ parallelism: Parallelism; gradientPrecision: GradientPrecision; syncEvery: number }>;

/**
 * The host's choices in the lobby override the file's. Applied to the text, not the parsed
 * config, so the parser re-checks everything (each mode has its own limits).
 */
export function withTrainingOptions(modelJson: string, overrides: TrainingOverrides): string {
  try {
    const doc = JSON.parse(modelJson);
    const training = doc?.training;
    if (typeof training !== "object" || training === null || Array.isArray(training)) return modelJson;
    return JSON.stringify({ ...doc, training: { ...training, ...overrides } }, null, 2);
  } catch {
    return modelJson;
  }
}
