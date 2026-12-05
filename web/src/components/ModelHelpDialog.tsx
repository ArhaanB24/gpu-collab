"use client";

/** Explains the model.json format; separate from RoomView so the example stays next to the parser. */
import { useEffect } from "react";
import { EXAMPLE_MODEL_JSON, MAX_CORPUS_CHARS, MAX_LAYERS, MODEL_FORMAT } from "@/lib/train/runFile";
import LIMITS from "@/lib/train/limits.json";

const range = ([lo, hi]: number[]) => `${lo}–${hi}`;
import { CopyButton } from "./CopyButton";

export function ModelHelpDialog({ onClose }: { onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    // Stop the page behind the dialog from scrolling along with it.
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = overflow;
    };
  }, [onClose]);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm" onClick={onClose} role="dialog" aria-modal="true" aria-label="How to define your model" data-testid="model-help">
      <div className="max-h-[90vh] w-full max-w-2xl space-y-3 overflow-y-auto rounded-lg border border-white/15 bg-[#12151c] p-5 shadow-2xl" onClick={(e) => e.stopPropagation()}>
        <h2 className="text-lg font-semibold">Bring your own model</h2>
        <p className="text-sm text-white/70">
          The host uploads two files. They are read as data and never executed. You describe a stack of layers; everyone in the room trains it.
        </p>
        <ol className="list-decimal space-y-2 pl-5 text-sm text-white/80">
          <li>
            <span className="mono">model.json</span> (format <span className="mono">{MODEL_FORMAT}</span>). Every key is required; there are no defaults.
          </li>
          <li>
            A plain-text training file (UTF-8, up to {MAX_CORPUS_CHARS.toLocaleString()} characters, at least <span className="mono">seqLen + 2</span> long). Each distinct character becomes one token.
          </li>
        </ol>
        <h3 className="text-sm font-medium">Layer types</h3>
        <ul className="list-disc space-y-1 pl-5 text-sm text-white/80">
          <li><span className="mono">attention</span> with <span className="mono">heads</span>: causal self-attention, mixes information across positions.</li>
          <li><span className="mono">mlp</span> with <span className="mono">hidden</span>: a two-layer feed-forward net applied to each position.</li>
          <li><span className="mono">conv</span> with <span className="mono">kernel</span>: a causal per-channel convolution over the previous <span className="mono">kernel</span> positions. A non-attention way to mix positions.</li>
        </ul>
        <p className="text-sm text-white/70">
          Each layer is <span className="mono">x + layer(LayerNorm(x))</span> and keeps the width <span className="mono">dModel</span>. A standard Transformer is <span className="mono">attention</span> then <span className="mono">mlp</span>, repeated. Embeddings, a final LayerNorm and the output head are always added around your layers.
        </p>
        <p className="text-sm text-white/70">The example below is a 6-block Transformer. Use <span className="mono">{`{ "repeat": n, "layers": [...] }`}</span> to repeat a group.</p>
        <pre className="mono overflow-x-auto rounded bg-black/40 p-3 text-xs">{EXAMPLE_MODEL_JSON}</pre>
        <ul className="list-disc space-y-1 pl-5 text-xs text-white/60">
          <li>dModel {range(LIMITS.dModel)} · seqLen {range(LIMITS.seqLen)} · heads {range(LIMITS.layers.attention.heads)} and dividing dModel · hidden {range(LIMITS.layers.mlp.hidden)} · kernel {range(LIMITS.layers.conv.kernel)}</li>
          <li>Up to {MAX_LAYERS} layers after expanding repeats. There is no parameter limit: before training starts, every device checks that its share of the model fits on its GPU. steps 1–500 · lr and adamEps above 0 and at most 1.</li>
          <li><span className="mono">training.parallelism</span>: <span className="mono">"data"</span> (every device trains the whole model on part of each step; fastest when the model fits on each device; microbatchSize {range(LIMITS.training.data.microbatchSize)}, microbatches {range(LIMITS.training.data.microbatches)}, at least one per device; optional <span className="mono">gradientPrecision</span> <span className="mono">"bf16"</span> (default, half the traffic) or <span className="mono">"f32"</span>, and <span className="mono">syncEvery</span> {range(LIMITS.training.data.syncEvery)} (default 1; above 1 averages weights every N steps instead of exchanging gradients every step)) or <span className="mono">"pipeline"</span> (layers split across devices; for models too big for one device; microbatchSize {range(LIMITS.training.pipeline.microbatchSize)}, microbatches {range(LIMITS.training.pipeline.microbatches)}).</li>
          <li>With N devices the layers are split into N consecutive stages, so you need at least N layers.</li>
          <li>The training text is sent to the coordinator and to every participant. Do not upload anything private.</li>
          <li>Not supported yet: other layer types (for example recurrent layers), changing the width between layers, pretrained weights, or running your own code.</li>
        </ul>
        <div className="sticky -bottom-5 -mb-5 flex gap-2 bg-[#12151c] pb-5 pt-2">
          <CopyButton text={EXAMPLE_MODEL_JSON} label="Copy example" />
          <button className="btn" onClick={onClose} autoFocus>Close</button>
        </div>
      </div>
    </div>
  );
}
