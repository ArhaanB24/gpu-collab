/**
 * Human-readable facts about a model (size, layer summary). Separate from layers.ts because the
 * UI and the lobby summary need these without pulling in any tensor code.
 */
import { classifierOutputs, LayerSpec, ModelConfig } from "./config";
import { layerParamCount } from "./layers";

export function countParams(m: ModelConfig): number {
  if (m.hiddenWidths) {
    const widths = [m.dModel, ...m.hiddenWidths, classifierOutputs(m)];
    return widths.slice(1).reduce((n, width, i) => n + (widths[i] + 1) * width, 0);
  }
  const embeddings = (m.vocab + m.seqLen) * m.dModel;
  const head = 2 * m.dModel + m.dModel * m.vocab;
  return embeddings + head + m.layers.reduce((n, l) => n + layerParamCount(m.dModel, l), 0);
}

export function describeLayer(l: LayerSpec): string {
  switch (l.type) {
    case "attention": return `attention (${l.heads} heads)`;
    case "mlp": return `mlp (hidden ${l.hidden})`;
    case "nn.Linear": return "linear";
    case "dense": return "dense";
    case "gelu": return "GELU";
    case "conv": return `conv (kernel ${l.kernel})`;
  }
}

const sameLayer = (a: LayerSpec, b: LayerSpec) => JSON.stringify(a) === JSON.stringify(b);

/** Smallest repeating unit of the layer list, or the whole list when it does not repeat. */
function repeatingUnit(layers: LayerSpec[]): { unit: LayerSpec[]; times: number } {
  for (let period = 1; period <= layers.length / 2; period++) {
    if (layers.length % period !== 0) continue;
    if (layers.every((l, i) => sameLayer(l, layers[i % period]))) return { unit: layers.slice(0, period), times: layers.length / period };
  }
  return { unit: layers, times: 1 };
}

export function describeLayers(layers: LayerSpec[]): string {
  const { unit, times } = repeatingUnit(layers);
  const body = unit.map(describeLayer).join(" → ");
  return times > 1 ? `(${body}) × ${times}` : body;
}
