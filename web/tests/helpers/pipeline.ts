/** In-memory pipeline harness: real StageRuntimes over a jittery async "network". */
import { EngineSpec, StageEngine } from "@/lib/train/engine";
import { createLegacyCpuEngine } from "@/lib/train/legacyEngine";
import { LayerSpec, RunConfig } from "@/lib/train/config";
import { Corpus } from "@/lib/train/dataset";
import { planStages } from "@/lib/train/planner";
import { StageRuntime, StepStats } from "@/lib/train/stageRuntime";
import { LogEvent } from "@/lib/logging/events";
import { TensorHeader } from "@/lib/protocol/frames";

/** Test-only text; the product ships no built-in corpus. */
export const TEST_CORPUS = [
  "a pipeline is a line of workers where each one does a single job and hands the result to the next.",
  "learning means making many small mistakes and keeping the corrections, one tiny step at a time.",
  "five friends shared one table and one lamp, and by evening the table held a clock and a kite.",
  "when the river rose the villagers passed buckets along a chain, and the cellar was dry by dawn.",
].join("\n");

/** Every layer kind, twice, so each pipeline test covers attention, mlp and conv boundaries. */
export const MIXED_LAYERS: LayerSpec[] = [
  { type: "attention", heads: 4 }, { type: "mlp", hidden: 64 }, { type: "conv", kernel: 3 },
  { type: "attention", heads: 2 }, { type: "mlp", hidden: 48 }, { type: "conv", kernel: 4 },
];

export const testConfig = (over: Partial<RunConfig> = {}): RunConfig => ({
  parallelism: "pipeline",
  corpus: TEST_CORPUS,
  model: { vocab: new Corpus(TEST_CORPUS).vocab, dModel: 32, seqLen: 16, initStd: 0.1, layers: MIXED_LAYERS },
  microbatchSize: 2,
  microbatches: 6,
  steps: 2,
  seed: 7,
  lr: 1e-2,
  adamEps: 1e-3,
  // Exact float32 by default so equivalence tests compare like with like; bf16 has its own tests.
  gradientPrecision: "f32",
  syncEvery: 1,
  ...over,
});

export interface PipelineResult {
  weights: Map<string, Float32Array>;
  steps: StepStats[];
  events: LogEvent[];
  losses: number[];
  maxQueueSeen: number;
}

export async function runPipeline(
  stages: number,
  cfg: RunConfig,
  makeEngine: (s: EngineSpec) => Promise<StageEngine> | StageEngine = createLegacyCpuEngine,
  opts: { jitterMs?: number; mutate?: (h: TensorHeader) => TensorHeader | null } = {},
): Promise<PipelineResult> {
  const plan = planStages(cfg.model.layers.length, Array.from({ length: stages }, (_, i) => `dev${i}`));
  const events: LogEvent[] = [];
  const steps: StepStats[] = [];
  let seq = 0;
  let maxQueueSeen = 0;
  const runtimes: StageRuntime[] = [];
  let done = 0;
  let failure: Error | null = null;
  const specs = plan.map((a, i) => ({ stage: i, stages, blockStart: a.blockStart, blockEnd: a.blockEnd }));
  const engines = await Promise.all(specs.map((spec) => makeEngine({ config: cfg, spec })));
  const finished = new Promise<void>((resolve, reject) => {
    plan.forEach((a, i) => {
      const rt = new StageRuntime(
        {
          engine: engines[i],
          send: (h, payload) => {
            const header = opts.mutate ? opts.mutate(h) : h;
            if (!header) return;
            const copy = Float32Array.from(payload);
            setTimeout(() => runtimes[header.dstStage].receive(header, copy), Math.random() * (opts.jitterMs ?? 3));
          },
          emit: (e) => {
            maxQueueSeen = Math.max(maxQueueSeen, e.queue ?? 0);
            events.push({ ...e, seq: seq++, tWall: e.t, source: "device", device: a.deviceId });
          },
          now: () => performance.now(),
          onStep: (s) => steps.push(s),
          onFinished: () => { if (++done === stages) resolve(); },
          onError: (err) => { failure = err; reject(err); },
        },
        { runId: "testrun", config: cfg, spec: specs[i] },
      );
      runtimes.push(rt);
    });
  });
  await Promise.all(runtimes.map((r) => r.init()));
  runtimes.forEach((r) => r.start());
  await finished;
  if (failure) throw failure;
  const weights = new Map<string, Float32Array>();
  // Runtimes release their stash on finish but keep model weights readable.
  for (const r of runtimes) for (const [k, v] of await r.weights()) weights.set(k, v);
  const losses = steps.filter((s) => s.loss !== undefined).sort((a, b) => a.step - b.step).map((s) => s.loss!);
  return { weights, steps, events, losses, maxQueueSeen };
}

export function maxAbsDiff(a: Map<string, Float32Array>, b: Map<string, Float32Array>): { name: string; diff: number } {
  let worst = { name: "", diff: 0 };
  if (a.size !== b.size) throw new Error(`param count differs ${a.size} vs ${b.size}`);
  for (const [name, x] of a) {
    const y = b.get(name);
    if (!y) throw new Error(`missing ${name}`);
    for (let i = 0; i < x.length; i++) {
      const d = Math.abs(x[i] - y[i]);
      if (d > worst.diff) worst = { name, diff: d };
    }
  }
  return worst;
}
