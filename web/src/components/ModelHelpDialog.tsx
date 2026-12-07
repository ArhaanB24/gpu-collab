"use client";

/** Explains the model.json format; separate from RoomView so the example stays next to the parser. */
import { useEffect } from "react";
import { EXAMPLE_MODEL_JSON, MAX_LAYERS, MODEL_FORMAT } from "@/lib/train/runFile";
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
        <ol className="list-decimal space-y-2 pl-5 text-sm text-white/80">
          <li>Choose a model preset, paste a configuration, or open a <code>model.json</code> file for a language model (<code>{MODEL_FORMAT}</code>) or numeric classifier (<code>gpu-collab/classifier@1</code>). Use the controls or edit the JSON directly.</li>
          <li>Add a UTF-8 TXT or CSV file. For language models, CSV headers, delimiters, and values all become training text. The coordinator and participating devices receive the corpus, so choose data you can share with everyone in the room.</li>
        </ol>
        <h3 className="text-sm font-medium">Prepared numeric data</h3>
        <p className="text-sm text-white/70">Choose the feed-forward classifier preset for labeled rows. Upload a headerless numeric CSV with your selected features followed by an integer class ID starting at zero. Set inputs, hidden widths, and classes in the editor. Select an activation for each hidden layer. Softmax trains with categorical cross-entropy. For two classes, sigmoid trains one output with binary cross-entropy. Each device trains on a share of the examples.</p>
        <h3 className="text-sm font-medium">Tokenization for language models</h3>
        <p className="text-sm text-white/70">Character mode is the default and supports {range(LIMITS.vocab)} distinct characters. Byte-pair encoding (BPE) starts with 256 UTF-8 bytes and learns frequent pairs from the first 64 KiB of your file. Set the BPE vocabulary target with <code>{'{"type":"bpe","vocabSize":512}'}</code> in the top-level <code>tokenizer</code> field. The corpus needs at least <code>seqLen + 2</code> tokens after encoding.</p>
        <h3 className="text-sm font-medium">Choose layers</h3>
        <ul className="list-disc space-y-1 pl-5 text-sm text-white/80">
          <li><code>attention</code> lets each position attend to itself and earlier positions. Its <code>heads</code> count must divide <code>dModel</code> evenly.</li>
          <li><code>mlp</code> applies two projections and a GELU activation at each position. Set <code>hidden</code> to the intermediate width.</li>
          <li><code>conv</code> mixes each channel across a window ending at the current position. Set the window size with <code>kernel</code>.</li>
          <li><code>dense</code> applies a learned affine projection. <code>gelu</code> applies a nonlinear activation. Like the three layers above, both use the residual formula <code>x + layer(LayerNorm(x))</code>.</li>
          <li><code>nn.Linear</code> applies a standalone projection from <code>dModel</code> to <code>dModel</code>. Bias defaults to enabled. Use <code>{'{"type":"nn.Linear","bias":false}'}</code> for weights only.</li>
        </ul>
        <p className="text-sm text-white/70">The app adds embeddings, a final LayerNorm, and an output head. This example repeats an attention layer and an MLP six times, forming 12 layers.</p>
        <pre className="mono overflow-x-auto rounded bg-black/40 p-3 text-xs">{EXAMPLE_MODEL_JSON}</pre>
        <h3 className="text-sm font-medium">Split the work</h3>
        <p className="text-sm text-white/70"><strong>Data parallel.</strong> Each device holds the full model and trains on a share of each step. Set <code>microbatchSize</code> to {range(LIMITS.training.data.microbatchSize)} and <code>microbatches</code> to {range(LIMITS.training.data.microbatches)}, with at least one microbatch per device. By default, devices exchange bf16 gradients every step. Use <code>gradientPrecision</code> to select f32, or set <code>syncEvery</code> above 1 (up to {LIMITS.training.data.syncEvery[1]}) to train locally between weight averages.</p>
        <p className="text-sm text-white/70"><strong>Pipeline.</strong> Devices take consecutive groups of layers, so you need at least one layer per device. Set <code>microbatchSize</code> to {range(LIMITS.training.pipeline.microbatchSize)} and <code>microbatches</code> to {range(LIMITS.training.pipeline.microbatches)}. This mode is the default when the JSON omits <code>training.parallelism</code>.</p>
        <h3 className="text-sm font-medium">Model limits</h3>
        <p className="text-sm text-white/70">Width {range(LIMITS.dModel)} · sequence length {range(LIMITS.seqLen)} · heads {range(LIMITS.layers.attention.heads)} · MLP hidden width {range(LIMITS.layers.mlp.hidden)} · convolution kernel {range(LIMITS.layers.conv.kernel)}.</p>
        <p className="text-sm text-white/70">Use up to {MAX_LAYERS} layers after expanding repeats and {range(LIMITS.training.steps)} training steps. Learning rate and Adam epsilon must be positive and at most 1. Each device tests whether its share fits in GPU memory before training begins.</p>
        <div className="sticky -bottom-5 -mb-5 flex gap-2 bg-[#12151c] pb-5 pt-2">
          <CopyButton text={EXAMPLE_MODEL_JSON} label="Copy example" />
          <button className="btn" onClick={onClose} autoFocus>Close</button>
        </div>
      </div>
    </div>
  );
}
