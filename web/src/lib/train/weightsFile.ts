/**
 * Serialises one stage's trained weights as a safetensors file. Separate from the runtime because
 * it is a pure format concern, and safetensors was chosen over a custom format so the result loads
 * in standard tools without a gpu-collab-specific reader.
 *
 * Tensor names are the absolute `l{i}.*` names, identical however the model was split, so the
 * files of all stages together form one complete model (see scripts/merge_weights.py).
 */
import { RunConfig } from "./config";
import { StageSpec, paramShapes } from "./model";

export const WEIGHTS_FORMAT = "gpu-collab/weights@1";

interface TensorEntry { name: string; shape: number[]; data: Float32Array }

/**
 * safetensors layout: u64 LE header length, JSON header padded to 8 bytes, raw tensor bytes.
 * Returned as parts (header, then one per tensor) so a large model becomes a Blob without ever
 * needing one contiguous buffer the size of the whole file.
 */
export function encodeSafetensorsParts(tensors: TensorEntry[], metadata: Record<string, string>): ArrayBuffer[] {
  const header: Record<string, unknown> = { __metadata__: metadata };
  let offset = 0;
  for (const t of tensors) {
    header[t.name] = { dtype: "F32", shape: t.shape, data_offsets: [offset, offset + t.data.byteLength] };
    offset += t.data.byteLength;
  }
  const json = new TextEncoder().encode(JSON.stringify(header));
  const headerLen = Math.ceil(json.length / 8) * 8;
  const head = new Uint8Array(8 + headerLen);
  new DataView(head.buffer).setBigUint64(0, BigInt(headerLen), true);
  head.set(json, 8);
  head.fill(0x20, 8 + json.length);
  return [head.buffer, ...tensors.map((t) => t.data.slice().buffer as ArrayBuffer)];
}

export function encodeSafetensors(tensors: TensorEntry[], metadata: Record<string, string>): Uint8Array {
  const parts = encodeSafetensorsParts(tensors, metadata);
  const out = new Uint8Array(parts.reduce((n, p) => n + p.byteLength, 0));
  let at = 0;
  for (const p of parts) {
    out.set(new Uint8Array(p), at);
    at += p.byteLength;
  }
  return out;
}

export function buildWeightsFile(
  runId: string,
  config: RunConfig,
  spec: StageSpec,
  weights: Map<string, Float32Array>,
): { fileName: string; parts: ArrayBuffer[] } {
  const shapes = paramShapes(config.model, spec);
  const tensors = [...weights].map(([name, data]) => {
    const def = shapes.get(name);
    if (!def) throw new Error(`weight '${name}' has no shape for stage ${spec.stage}`);
    return { name, shape: def.shape, data };
  });
  const activations = config.model.activations ?? [];
  const classifierMetadata = {
    task: "classification",
    activation: new Set(activations).size > 1 ? "mixed" : activations[0] ?? "relu",
    output: "logits",
    output_activation: config.model.outputActivation ?? "softmax",
  };
  const metadata = {
    format: WEIGHTS_FORMAT,
    run_id: runId,
    stage: String(spec.stage),
    stages: String(spec.stages),
    steps: String(config.steps),
    model: JSON.stringify(config.model),
    // Vocabulary is derived from the training text, so token ids are meaningless without it.
    ...(config.model.hiddenWidths ? classifierMetadata : config.tokenizer ? { tokenizer: JSON.stringify({ ...config.tokenizer, encoding: "utf8", blockBytes: 1024 }) } : { vocab_chars: JSON.stringify([...new Set(config.corpus)].sort()) }),
  };
  const name = spec.stages === 1 ? "full-model" : `stage${spec.stage + 1}of${spec.stages}`;
  return {
    fileName: `gpu-collab-${runId.slice(0, 8)}-${name}.safetensors`,
    parts: encodeSafetensorsParts(tensors, metadata),
  };
}
