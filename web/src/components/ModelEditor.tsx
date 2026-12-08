import { useLayoutEffect, useRef } from "react";
import { ACTIVATIONS } from "@/lib/train/config";
import { EXAMPLE_MODEL_JSON } from "@/lib/train/runFile";
import { CopyButton } from "./CopyButton";

export function readModelDocument(text: string | null) {
  try {
    const doc = JSON.parse(text ?? "");
    if (isObject(doc) && isObject(doc.model) && isObject(doc.training)) {
      return { ...doc, model: doc.model, training: doc.training };
    }
  } catch {
    // The room displays parser errors so the user can fix an incomplete draft.
  }
  return null;
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const PRESETS = {
  small: { label: "Small transformer", width: 64, length: 32, repeats: 2 },
  standard: { label: "Standard transformer", width: 128, length: 64, repeats: 6 },
  large: { label: "Large transformer (about 100M parameters)", width: 1024, length: 128, repeats: 8 },
  deeper: { label: "Deeper transformer", width: 256, length: 128, repeats: 8 },
};

const FIELDS = [
  { section: "model", key: "dModel", label: "Model width", values: [32, 64, 128, 256, 512] },
  { section: "model", key: "seqLen", label: "Sequence length", values: [16, 32, 64, 128, 256] },
  { section: "training", key: "microbatchSize", label: "Sequences per microbatch", values: [1, 2, 4, 8] },
  { section: "training", key: "microbatches", label: "Microbatches per step", values: [2, 4, 8, 16, 32] },
  { section: "training", key: "lr", label: "Learning rate", values: [0.0001, 0.001, 0.003, 0.01] },
] as const;

function highlightJson(text: string) {
  const tokens = /"(?:[^"\\\n]|\\[^\n])*"(?=\s*:)|"(?:[^"\\\n]|\\[^\n])*"?|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|\b(?:true|false|null)\b|[{}\[\],:]/g;
  const parts = [];
  let end = 0;
  for (const match of text.matchAll(tokens)) {
    const token = match[0];
    const index = match.index;
    parts.push(text.slice(end, index));
    end = index + token.length;
    const color = token.startsWith('"')
      ? (/^\s*:/.test(text.slice(end)) ? "text-sky-300" : "text-emerald-300")
      : /^-?\d/.test(token) ? "text-amber-300"
        : /^[a-z]/.test(token) ? "text-violet-300" : "text-slate-400";
    parts.push(<span key={index} className={color}>{token}</span>);
  }
  parts.push(text.slice(end));
  return parts;
}

export function ModelEditor({ text, onChange, disabled }: {
  text: string | null;
  onChange(text: string): void;
  disabled: boolean;
}) {
  const doc = readModelDocument(text);
  const layers = doc?.model.layers;
  const classifier = doc && "format" in doc && doc.format === "gpu-collab/classifier@1";
  const hidden = Array.isArray(doc?.model.hidden) ? doc.model.hidden : [];
  const rawActivations = doc?.model.activations;
  const activations = hidden.map((_, i) => Array.isArray(rawActivations) ? rawActivations[i] : rawActivations ?? "relu");

  function updateModel(settings: Record<string, unknown>) {
    if (doc) onChange(JSON.stringify({ ...doc, model: { ...doc.model, ...settings } }, null, 2));
  }
  const input = useRef<HTMLTextAreaElement>(null);
  const highlight = useRef<HTMLPreElement>(null);

  function syncScroll() {
    if (input.current && highlight.current) {
      highlight.current.scrollTop = input.current.scrollTop;
      highlight.current.scrollLeft = input.current.scrollLeft;
    }
  }

  useLayoutEffect(syncScroll, [text]);

  function applyPreset(key: keyof typeof PRESETS | "classifier") {
    if (key === "classifier") {
      onChange(JSON.stringify({
        format: "gpu-collab/classifier@1",
        model: { inputs: 2, hidden: [64, 32], classes: 2, initStd: 0.05 },
        training: { parallelism: "data", microbatchSize: 16, microbatches: 8, steps: 50, lr: 0.003, adamEps: 1e-8, seed: 1234 },
      }, null, 2));
      return;
    }
    const preset = PRESETS[key];
    const example = readModelDocument(EXAMPLE_MODEL_JSON)!;
    onChange(JSON.stringify({
      ...example,
      training: key === "large" ? { ...example.training, microbatches: 32 } : example.training,
      model: {
        ...example.model,
        dModel: preset.width,
        seqLen: preset.length,
        layers: [{ repeat: preset.repeats, layers: [{ type: "attention", heads: 4 }, { type: "mlp", hidden: preset.width * 4 }] }],
      },
    }, null, 2));
  }

  function updateLayers(next: unknown[]) {
    if (doc) onChange(JSON.stringify({ ...doc, model: { ...doc.model, layers: next } }, null, 2));
  }

  return (
    <fieldset className="space-y-3 text-sm" disabled={disabled}>
      <legend className="mb-2 font-medium">Model configuration</legend>
      <label className="flex flex-wrap items-center gap-2">
        <span>Replace with preset</span>
        <select className="input" value="" onChange={(e) => applyPreset(e.currentTarget.value as keyof typeof PRESETS)}>
          <option value="" disabled>Choose a preset</option>
          <option value="classifier">Feed-forward classifier</option>
          {Object.entries(PRESETS).map(([key, preset]) => <option key={key} value={key}>{preset.label}</option>)}
        </select>
      </label>
      {doc && classifier && (
        <div className="space-y-2">
          <p>Upload a headerless numeric CSV. Put your selected features first and the zero-based class ID last.</p>
          <div className="grid grid-cols-2 gap-2">
            {(["inputs", "classes"] as const).map(key => (
              <label key={key}>{key === "inputs" ? "Input features" : "Output classes"}
                <input className="input w-full" type="number" min={key === "inputs" ? 1 : 2} max={key === "inputs" ? 8192 : 512}
                  value={typeof doc.model[key] === "number" ? doc.model[key] : ""}
                  onChange={e => updateModel({ [key]: e.target.value === "" ? null : Number(e.target.value) })} />
              </label>
            ))}
          </div>
          {hidden.map((width, i) => (
            <div key={i} className="grid grid-cols-2 gap-2">
              <label>Hidden {i + 1} width
                <input className="input w-full" type="number" min={1} max={32768} value={typeof width === "number" ? width : ""}
                  onChange={e => updateModel({ hidden: hidden.map((w, j) => i === j ? e.target.valueAsNumber : w) })} />
              </label>
              <label>Hidden {i + 1} activation
                <select aria-label={`Hidden ${i + 1} activation`} className="input w-full" value={activations[i]} onChange={e => updateModel({ activations: activations.map((a, j) => i === j ? e.target.value : a) })}>
                  {ACTIVATIONS.map(a => <option key={a} value={a}>{a}</option>)}
                </select>
              </label>
            </div>
          ))}
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn-ghost" onClick={() => updateModel({ hidden: [...hidden, 64], activations: [...activations, "relu"] })}>Add hidden layer</button>
            <button type="button" className="btn-ghost" disabled={!hidden.length} onClick={() => updateModel({ hidden: hidden.slice(0, -1), activations: activations.slice(0, -1) })}>Remove last hidden layer</button>
          </div>
          <label>Output activation
            <select aria-label="Output activation" className="input w-full" value={String(doc.model.outputActivation ?? "softmax")} onChange={e => updateModel({ outputActivation: e.target.value })}>
              <option value="softmax">Softmax · categorical cross-entropy</option>
              <option value="sigmoid" disabled={doc.model.classes !== 2}>Sigmoid · binary cross-entropy (2 classes)</option>
            </select>
          </label>
        </div>
      )}
      {doc && !classifier && (
        <label className="flex items-center gap-2">Tokenizer
          <select className="input" value={("tokenizer" in doc && doc.tokenizer) ? "bpe" : "character"} onChange={(e) => {
            const next = { ...doc, tokenizer: e.target.value === "bpe" ? { type: "bpe", vocabSize: 512 } : undefined };
            onChange(JSON.stringify(next, null, 2));
          }}>
            <option value="character">Character</option>
            <option value="bpe">Byte-pair encoding (BPE)</option>
          </select>
        </label>
      )}
      {doc && (
        <div className="grid grid-cols-2 gap-2">
          <label className="min-w-0 space-y-1 text-xs text-white/70">
            <span>Training steps</span>
            <input className="input w-full" type="number" min={1} step={1}
              value={typeof doc.training.steps === "number" ? doc.training.steps : ""}
              onChange={e => onChange(JSON.stringify({
                ...doc, training: { ...doc.training, steps: e.currentTarget.valueAsNumber },
              }, null, 2))} />
          </label>
          {FIELDS.filter(field => !classifier || field.section === "training").map(({ section, key, label, values }) => {
            const current = doc[section][key];
            const options = typeof current === "number" ? [...new Set([...values, current])].sort((a, b) => a - b) : values;
            return (
              <label key={key} className="min-w-0 space-y-1 text-xs text-white/70">
                <span>{label}</span>
                <select className="input w-full" value={typeof current === "number" ? current : ""} onChange={(e) => onChange(JSON.stringify({
                  ...doc, [section]: { ...doc[section], [key]: Number(e.currentTarget.value) },
                }, null, 2))}>
                  <option value="" disabled>Choose a value</option>
                  {options.map((value) => <option key={value} value={value}>{value}</option>)}
                </select>
              </label>
            );
          })}
        </div>
      )}
      {Array.isArray(layers) && (
        <div className="flex flex-wrap gap-2 text-xs">
          <button type="button" className="btn-ghost" onClick={() => updateLayers([...layers, { type: "attention", heads: 1 }])}>Add attention</button>
          <button type="button" className="btn-ghost" onClick={() => updateLayers([...layers, { type: "mlp", hidden: 128 }])}>Add MLP</button>
          <button type="button" className="btn-ghost" onClick={() => updateLayers([...layers, { type: "conv", kernel: 3 }])}>Add convolution</button>
          <button type="button" className="btn-ghost" onClick={() => updateLayers([...layers, { type: "nn.Linear" }])}>Add linear layer</button>
          <button type="button" className="btn-ghost" onClick={() => updateLayers([...layers, { type: "dense" }])}>Add dense</button>
          <button type="button" className="btn-ghost" onClick={() => updateLayers([...layers, { type: "gelu" }])}>Add GELU</button>
          <button type="button" className="btn-ghost" disabled={layers.length <= 1} onClick={() => updateLayers(layers.slice(0, -1))}>Remove last entry</button>
        </div>
      )}
      <div className="space-y-1">
        <label htmlFor="model-json">model.json</label>
        <div className="json-editor rounded-md bg-black/40">
          <pre ref={highlight} className="mono" aria-hidden="true">{highlightJson(text ?? "")}{text?.endsWith("\n") ? " " : null}</pre>
          <textarea ref={input} id="model-json" className="input mono" rows={12} spellCheck={false} autoCapitalize="off" autoComplete="off" placeholder="Paste model.json here or choose a preset." value={text ?? ""} onChange={(e) => onChange(e.currentTarget.value)} onScroll={syncScroll} />
        </div>
      </div>
      {text && (
        <div className="flex flex-wrap gap-2">
          <CopyButton text={text} label="Copy JSON" />
          <button type="button" className="btn-ghost" disabled={!doc} onClick={() => onChange(JSON.stringify(doc, null, 2))}>Format JSON</button>
        </div>
      )}
    </fieldset>
  );
}
