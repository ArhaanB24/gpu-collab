/** In-memory data-parallel harness: real DataParallelRuntimes on TF.js CPU engines over a jittery async network. */
import { StageEngine } from "@/lib/train/engine";
import { RunConfig } from "@/lib/train/config";
import { createTfEngine } from "@/lib/train/tfjs/tfStageEngine";
import { DataParallelRuntime, DataStepStats } from "@/lib/train/data/dataParallelRuntime";
import { ExchangeHeader, RELAY_FANOUT } from "@/lib/protocol/frames";
import { LogEvent } from "@/lib/logging/events";

export type Route = "direct" | "relay";

export interface DataHarnessOptions {
  route?: (a: number, b: number) => Route;
  jitterMs?: number;
  /** Multiplies each replica's clock, so its measured ms/microbatch looks slower or faster. */
  clockScale?: number[];
  checksumInterval?: number;
  /** Return null to drop a frame; may rewrite it. */
  mutate?: (h: ExchangeHeader, to: number) => ExchangeHeader | null;
  /** Extra delay for a frame, on top of jitter. */
  delayMs?: (h: ExchangeHeader, to: number) => number;
  /** Called after each replica finishes a step; may perturb its engine or stop runtimes. */
  afterStep?: (replica: number, step: number, ctx: { engines: StageEngine[]; runtimes: DataParallelRuntime[] }) => Promise<void> | void;
}

export interface DataHarnessResult {
  weights: Map<string, Float32Array>[];
  losses: number[];
  stats: DataStepStats[];
  events: LogEvent[];
  errors: Error[];
  finished: number;
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export async function runDataParallel(R: number, cfg: RunConfig, opts: DataHarnessOptions = {}): Promise<DataHarnessResult> {
  const route = opts.route ?? (() => "relay");
  const engines = await Promise.all(Array.from({ length: R }, () => createTfEngine({ config: cfg, spec: { stage: 0, stages: 1, blockStart: 0, blockEnd: cfg.model.layers.length } }, "cpu")));
  const result: DataHarnessResult = { weights: [], losses: [], stats: [], events: [], errors: [], finished: 0 };
  const runtimes: DataParallelRuntime[] = [];
  let settled = 0;
  let done!: () => void;
  const allSettled = new Promise<void>((r) => (done = r));
  const settle = () => { if (++settled === R) done(); };

  const deliver = (h: ExchangeHeader, payload: Float32Array, to: number) => {
    const header = opts.mutate ? opts.mutate(h, to) : h;
    if (!header) return;
    const copy = Float32Array.from(payload);
    const delay = Math.random() * (opts.jitterMs ?? 2) + (opts.delayMs?.(header, to) ?? 0);
    setTimeout(() => runtimes[to].receive(header, copy), delay);
  };

  for (let r = 0; r < R; r++) {
    const scale = opts.clockScale?.[r] ?? 1;
    runtimes.push(new DataParallelRuntime(
      {
        engine: engines[r],
        send: (h, payload) => {
          const targets = h.dstStage === RELAY_FANOUT ? h.relayTo! : [h.dstStage];
          for (const to of targets) deliver(h, payload, to);
        },
        route: (peer) => route(Math.min(r, peer), Math.max(r, peer)),
        emit: (e) => result.events.push({ ...e, seq: result.events.length, tWall: e.t, source: "device", device: `dev${r}` }),
        now: () => performance.now() * scale,
        onStep: async (s) => {
          result.stats.push(s);
          if (r === 0 && s.loss !== undefined) result.losses.push(s.loss);
          await opts.afterStep?.(r, s.step, { engines, runtimes });
        },
        onFinished: () => { result.finished++; settle(); },
        // Mirrors the coordinator: one replica failing ends the run for everyone.
        onError: (err) => { result.errors.push(err); settle(); runtimes.forEach((rt, i) => i !== r && rt.stop("run failed")); },
        onStopped: settle,
      },
      { runId: "dprun", config: cfg, replica: r, replicas: R, checksumInterval: opts.checksumInterval },
    ));
  }
  const timings = await Promise.all(runtimes.map((rt) => rt.probe()));
  runtimes.forEach((rt) => rt.start(timings));
  await Promise.race([allSettled, sleep(60_000).then(() => { throw new Error("data-parallel harness timed out (a replica hung)"); })]);
  for (const e of engines) result.weights.push(await e.weights());
  engines.forEach((e) => e.dispose());
  return result;
}
