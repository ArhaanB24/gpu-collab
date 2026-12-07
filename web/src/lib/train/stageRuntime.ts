/**
 * Per-device pipeline stage runtime: schedule, routing, validation and accounting.
 * Separate from the math (model.ts) and from transport so it can be driven by an in-memory
 * network in tests and by WebSocket frames in the browser worker.
 *
 * Schedule (1F1B, bounded): stage s may hold at most S-s microbatches whose backward has
 * not finished. Backward work always has priority over new forward work, which bounds
 * activation memory and lets forward/backward overlap across devices. The last stage fuses
 * forward + loss + backward, so it never stashes anything.
 *
 * Weights are fixed within a step: a stage updates only after its own M-th backward, and any
 * message for step k+1 waits in the queue until the stage reaches step k+1.
 */
import { RunConfig, boundaryBytes, tokensPerStep } from "./config";
import { Corpus } from "./dataset";
import { EngineTensor, StageEngine } from "./engine";
import { StageSpec } from "./model";
import { TensorHeader, TensorType, makeMsgId, validateHeader } from "../protocol/frames";
import { EventKind, LogEvent, Severity } from "../logging/events";

export type EmitFn = (e: Omit<LogEvent, "seq" | "tWall" | "source" | "device">) => void;

export interface StepStats {
  step: number;
  stage: number;
  computeMs: number;
  waitMs: number;
  /** Time spent reading tensors back and handing frames to the transport. */
  transferMs: number;
  wallMs: number;
  bytesSent: number;
  bytesRecv: number;
  /** Only on the last stage: mean per-token loss for the step. */
  loss?: number;
}

export interface RuntimeDeps {
  engine: StageEngine;
  send(header: TensorHeader, payload: Float32Array): void;
  emit: EmitFn;
  now(): number;
  onStep(stats: StepStats): void;
  /** Receives this stage's final weights; they are read back before any GPU state is released. */
  onFinished(weights: Map<string, Float32Array>): void;
  onError(err: Error): void;
}

export interface StageRunInfo {
  runId: string;
  config: RunConfig;
  spec: StageSpec;
}

interface Queued { header: TensorHeader; payload: Float32Array }

export class StageRuntime {
  private step = 0;
  private fwdQueue = new Map<string, Queued>();
  private bwdQueue = new Map<string, Queued>();
  private stash = new Map<number, EngineTensor>();
  private nextFwd = 0;
  private bwdDone = 0;
  private queuedBytes = 0;
  private busy = false;
  private stopped = false;
  private started = false;
  private idleSince: number | null = null;
  private lossSum = 0;
  private stats!: StepStats;
  private stepStart = 0;

  private readonly S: number;
  private readonly s: number;
  private readonly B: number;
  private readonly T: number;
  private readonly M: number;
  private readonly limit: number;
  private readonly actShape: number[];
  private readonly maxQueuedBytes: number;
  private readonly corpus: Corpus;

  constructor(private deps: RuntimeDeps, private info: StageRunInfo) {
    const c = info.config;
    this.S = info.spec.stages;
    this.s = info.spec.stage;
    this.B = c.microbatchSize;
    this.T = c.model.seqLen;
    this.M = c.microbatches;
    this.limit = this.S - this.s;
    this.corpus = new Corpus(c.corpus, c.tokenizer);
    this.actShape = [this.B * this.T, c.model.dModel];
    // Upstream may be one microbatch ahead of our limit, plus slack for the next step's first sends.
    this.maxQueuedBytes = (this.S + 2) * boundaryBytes(c);
  }

  private get first() { return this.s === 0; }
  private get last() { return this.s === this.S - 1; }

  private log(kind: EventKind, f: Partial<Omit<LogEvent, "kind" | "t" | "stage" | "run">> = {}, sev: Severity = "info") {
    this.deps.emit({ kind, sev, t: this.deps.now(), stage: this.s, run: this.info.runId, ...f });
  }

  async init(): Promise<void> {
    this.log("info", { msg: "stage initialised", data: { blockStart: this.info.spec.blockStart, blockEnd: this.info.spec.blockEnd, hasEmbed: this.first, hasHead: this.last, backend: this.deps.engine.name } });
    this.resetStats();
  }

  start(): void {
    if (this.started) return;
    this.started = true;
    this.stepStart = this.deps.now();
    this.log("run_start", { step: 0, msg: "run started", data: { stages: this.S, microbatches: this.M, tokensPerStep: tokensPerStep(this.info.config) } });
    this.idleSince = this.deps.now();
    void this.pump();
  }

  stop(reason: string): void {
    if (this.stopped) return;
    this.stopped = true;
    this.log("cancel", { msg: `stage stopped: ${reason}` }, "warn");
    this.release();
  }

  weights() { return this.deps.engine.weights(); }

  /** Called by the transport for every tensor frame addressed to this stage. */
  receive(header: TensorHeader, payload: Float32Array): void {
    if (this.stopped) return;
    const err = validateHeader(header, payload.length, { runId: this.info.runId, stages: this.S, expectedShape: this.actShape });
    const wrongDst = header.dstStage !== this.s;
    const expected = header.type === "activation" ? this.s - 1 : this.s + 1;
    if (err || wrongDst || header.srcStage !== expected) return this.fail(new Error(`rejected frame ${header.msgId}: ${err ?? "wrong route"}`));
    const queue = header.type === "activation" ? this.fwdQueue : this.bwdQueue;
    const key = `${header.step}:${header.mb}`;
    if (queue.has(key) || header.step < this.step) return this.fail(new Error(`duplicate or stale frame ${header.msgId}`));
    this.queuedBytes += payload.byteLength;
    if (this.queuedBytes > this.maxQueuedBytes) return this.fail(new Error(`queued bytes ${this.queuedBytes} exceed bound ${this.maxQueuedBytes}`));
    queue.set(key, { header, payload });
    this.stats.bytesRecv += payload.byteLength;
    this.log("tensor_recv", { step: header.step, mb: header.mb, msg: header.msgId, bytes: payload.byteLength, shape: header.shape, queue: this.fwdQueue.size + this.bwdQueue.size, data: { type: header.type, src: header.srcStage } });
    void this.pump();
  }

  private fail(err: Error) {
    this.log("error", { msg: err.message }, "error");
    this.stopped = true;
    this.release();
    this.deps.onError(err);
  }

  private release() {
    for (const t of this.stash.values()) this.deps.engine.free(t);
    this.stash.clear();
    this.fwdQueue.clear();
    this.bwdQueue.clear();
    this.queuedBytes = 0;
  }

  private resetStats() {
    this.stats = { step: this.step, stage: this.s, computeMs: 0, waitMs: 0, transferMs: 0, wallMs: 0, bytesSent: 0, bytesRecv: 0 };
  }

  private takeQueued(queue: Map<string, Queued>, mb?: number): Queued | undefined {
    for (const [key, q] of queue) {
      if (q.header.step !== this.step) continue;
      if (mb !== undefined && q.header.mb !== mb) continue;
      queue.delete(key);
      this.queuedBytes -= q.payload.byteLength;
      return q;
    }
    return undefined;
  }

  private hasQueued(queue: Map<string, Queued>): boolean {
    for (const q of queue.values()) if (q.header.step === this.step) return true;
    return false;
  }

  private nextTask(): "bwd" | "fwd" | "fused" | null {
    if (this.bwdDone >= this.M) return null;
    if (this.last) return this.first ? (this.nextFwd < this.M ? "fused" : null) : this.hasQueued(this.fwdQueue) ? "fused" : null;
    if (this.hasQueued(this.bwdQueue)) return "bwd";
    if (this.stash.size >= this.limit) return null;
    if (this.first) return this.nextFwd < this.M ? "fwd" : null;
    return this.hasQueued(this.fwdQueue) ? "fwd" : null;
  }

  private async pump(): Promise<void> {
    if (this.busy || this.stopped) return;
    this.busy = true;
    try {
      for (let task = this.nextTask(); task && !this.stopped; task = this.nextTask()) {
        this.noteWaitEnd();
        if (task === "bwd") await this.runBackward();
        else if (task === "fwd") await this.runForward();
        else await this.runFused();
        if (this.bwdDone >= this.M) await this.finishStep();
        if (this.stopped) return;
        this.idleSince = this.deps.now();
      }
      if (!this.stopped && this.idleSince === null) this.idleSince = this.deps.now();
    } catch (e) {
      this.fail(e instanceof Error ? e : new Error(String(e)));
    } finally {
      this.busy = false;
    }
    // A frame may have arrived while the last task was finishing.
    if (!this.stopped && this.nextTask()) void this.pump();
  }

  private noteWaitEnd() {
    if (this.idleSince === null) return;
    const dur = this.deps.now() - this.idleSince;
    this.idleSince = null;
    if (dur < 0.5) return;
    this.stats.waitMs += dur;
    const reason = this.stash.size >= this.limit ? "inflight_limit" : this.stash.size > 0 ? "waiting_gradient" : "waiting_activation";
    this.log("wait", { step: this.step, durMs: dur, msg: reason, queue: this.fwdQueue.size + this.bwdQueue.size, data: { inflight: this.stash.size } });
  }

  private inputFor(mb: number, q?: Queued): EngineTensor {
    const e = this.deps.engine;
    if (this.first) return e.inputIds(this.corpus.sampleBatch(this.info.config.seed, this.step, mb, this.B, this.T).ids);
    return e.inputActivation(q!.payload);
  }

  private async emitTensor(type: TensorType, mb: number, dst: number, t: EngineTensor) {
    const t0 = this.deps.now();
    const data = await this.deps.engine.download(t);
    const header: TensorHeader = { runId: this.info.runId, step: this.step, mb, msgId: makeMsgId(this.info.runId, this.step, mb, type, this.s), type, srcStage: this.s, dstStage: dst, shape: this.actShape, dtype: "f32" };
    this.deps.send(header, data);
    const dur = this.deps.now() - t0;
    this.stats.transferMs += dur;
    this.stats.bytesSent += data.byteLength;
    this.log("tensor_send", { step: this.step, mb, msg: header.msgId, bytes: data.byteLength, shape: header.shape, durMs: dur, data: { type, dst } });
  }

  private async timed<T>(kind: "fwd" | "bwd", mb: number, fn: () => Promise<T>): Promise<T> {
    this.log(`${kind}_start`, { step: this.step, mb, queue: this.stash.size });
    const t0 = this.deps.now();
    const r = await fn();
    const dur = this.deps.now() - t0;
    this.stats.computeMs += dur;
    this.log(`${kind}_end`, { step: this.step, mb, durMs: dur, queue: this.stash.size });
    return r;
  }

  private async runForward() {
    const e = this.deps.engine;
    const q = this.first ? undefined : this.takeQueued(this.fwdQueue);
    const mb = this.first ? this.nextFwd++ : q!.header.mb;
    const input = this.inputFor(mb, q);
    this.stash.set(mb, input);
    const out = await this.timed("fwd", mb, async () => {
      const o = e.forward(input);
      await e.sync();
      return o;
    });
    await this.emitTensor("activation", mb, this.s + 1, out);
    e.free(out);
  }

  private async runBackward() {
    const e = this.deps.engine;
    const q = this.takeQueued(this.bwdQueue)!;
    const mb = q.header.mb;
    const input = this.stash.get(mb);
    if (!input) throw new Error(`gradient for unknown microbatch ${mb}`);
    const dIn = await this.timed("bwd", mb, async () => {
      const d = e.backward(input, q.payload);
      await e.sync();
      return d;
    });
    e.free(input);
    this.stash.delete(mb);
    if (dIn) {
      await this.emitTensor("gradient", mb, this.s - 1, dIn);
      e.free(dIn);
    }
    this.bwdDone++;
  }

  private async runFused() {
    const e = this.deps.engine;
    const q = this.first ? undefined : this.takeQueued(this.fwdQueue);
    const mb = this.first ? this.nextFwd++ : q!.header.mb;
    const input = this.inputFor(mb, q);
    const batch = this.corpus.sampleBatch(this.info.config.seed, this.step, mb, this.B, this.T);
    const scale = 1 / tokensPerStep(this.info.config);
    this.log("fwd_start", { step: this.step, mb, queue: this.stash.size });
    const t0 = this.deps.now();
    const { dInput, lossSum } = e.forwardLossBackward(input, batch.targets, scale);
    const mbLoss = await lossSum;
    const dur = this.deps.now() - t0;
    this.stats.computeMs += dur;
    this.lossSum += mbLoss;
    this.log("bwd_end", { step: this.step, mb, durMs: dur, data: { fused: true, mbLoss: mbLoss / (this.B * this.T) } });
    e.free(input);
    if (dInput) {
      await this.emitTensor("gradient", mb, this.s - 1, dInput);
      e.free(dInput);
    }
    this.bwdDone++;
  }

  private async finishStep() {
    const e = this.deps.engine;
    this.log("optimizer", { step: this.step, msg: "optimizer update" });
    const t0 = this.deps.now();
    e.optimizerUpdate();
    await e.sync();
    const dur = this.deps.now() - t0;
    this.stats.computeMs += dur;
    this.log("optimizer", { step: this.step, durMs: dur, msg: "optimizer update done" });
    const now = this.deps.now();
    this.stats.wallMs = now - this.stepStart;
    if (this.last) {
      this.stats.loss = this.lossSum / tokensPerStep(this.info.config);
      this.log("loss", { step: this.step, data: { loss: this.stats.loss } });
    }
    const tps = tokensPerStep(this.info.config) / (this.stats.wallMs / 1000);
    this.log("throughput", { step: this.step, data: { tokensPerSec: tps, computeMs: this.stats.computeMs, waitMs: this.stats.waitMs, transferMs: this.stats.transferMs } });
    this.deps.onStep(this.stats);
    this.step++;
    this.nextFwd = 0;
    this.bwdDone = 0;
    this.lossSum = 0;
    this.stepStart = now;
    this.resetStats();
    if (this.step >= this.info.config.steps) {
      this.log("run_end", { step: this.step, msg: "run complete" });
      const weights = await e.weights();
      this.stopped = true;
      this.release();
      this.deps.onFinished(weights);
    }
  }
}
