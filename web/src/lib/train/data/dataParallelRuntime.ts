/**
 * Data-parallel replica: trains its share of each step's microbatches on the whole model,
 * streams its gradient to every other replica, sums everyone's in a fixed order (bit-identical
 * everywhere), then updates. Separate from the pipeline StageRuntime because nothing about the
 * schedule is shared: no neighbours, no 1F1B, one all-to-all exchange per step.
 *
 * Equivalence with one device holds because microbatches keep global indices and the loss scale
 * is global (1/tokensPerStep), so the sum of replica gradients is the solo gradient.
 */
import { EngineSpec, StageEngine } from "../engine";
import { RunConfig, tokensPerStep } from "../config";
import { ClassificationRows } from "../classifier";
import { Corpus } from "../dataset";
import { paramShapes } from "../model";
import { rehearseUpdate } from "../fitProbe";
import { roundToBf16 } from "./bf16";
import { EmitFn, StepStats } from "../stageRuntime";
import { allocateMicrobatches } from "./allocation";
import { firstDisagreeing } from "./checksum";
import { EXCHANGE_CHUNK_VALUES, ChecksumCollector, GradientCollector, ReplicaMeta, StateCollector, StoppedError, chunkCount, chunked } from "./exchange";
import { ExchangeContext, ExchangeHeader, ExchangeType, RELAY_FANOUT, makeExchangeMsgId, validateExchangeHeader } from "../../protocol/frames";
import { EventKind, LogEvent, Severity } from "../../logging/events";

const DEFAULT_CHECKSUM_INTERVAL = 20;


/** A peer's frame failed validation. Carries the sender so the coordinator blames it, not us. */
export class PeerFrameError extends Error {
  constructor(readonly peer: number, message: string) {
    super(message);
  }
}

/** Training blew up (NaN/Inf loss). Not any device's fault, so it carries no blame. */
export class DivergedError extends Error {
  constructor(step: number) {
    super(`training diverged at step ${step} (loss is not a finite number); lower the learning rate`);
  }
}

export interface DataStepStats extends StepStats {
  syncMs: number;
  resyncs: number;
  mbStart: number;
  mbEnd: number;
}

export interface DataDeps {
  engine: StageEngine;
  /** Transport: deliver to `dstStage`, or to every `relayTo` replica when dstStage is RELAY_FANOUT. */
  send(h: ExchangeHeader, payload: Float32Array): void;
  route(peer: number): "direct" | "relay";
  emit: EmitFn;
  now(): number;
  onStep(stats: DataStepStats): void | Promise<void>;
  onFinished(finalChecksum: Float32Array): void;
  onError(err: Error): void;
  onStopped?(): void;
}

export interface DataRunInfo {
  runId: string;
  config: RunConfig;
  replica: number;
  replicas: number;
  checksumInterval?: number;
}

export const replicaSpec = (config: RunConfig): EngineSpec["spec"] => ({ stage: 0, stages: 1, blockStart: 0, blockEnd: config.model.layers.length });

export class DataParallelRuntime {
  private step = 0;
  private stopped = false;
  private started = false;
  private ms: number[] = [];
  private resyncs = 0;
  private bytesRecv = 0;
  private grads = new Map<number, GradientCollector>();
  private states = new Map<number, StateCollector>();
  private rounds: ChecksumCollector[] = [];
  private readonly corpus: Corpus | ClassificationRows;
  private readonly ctx: ExchangeContext;
  private readonly peers: number[];
  private readonly interval: number;

  constructor(private deps: DataDeps, private info: DataRunInfo) {
    const { model, corpus, tokenizer } = info.config;
    this.corpus = model.hiddenWidths ? new ClassificationRows(corpus, model.dModel, model.vocab) : new Corpus(corpus, tokenizer);
    this.peers = Array.from({ length: info.replicas }, (_, i) => i).filter((i) => i !== info.replica);
    this.interval = info.checksumInterval ?? DEFAULT_CHECKSUM_INTERVAL;
    this.ctx = {
      runId: info.runId,
      replicas: info.replicas,
      paramCount: deps.engine.paramCount(),
      tensorCount: paramShapes(info.config.model, replicaSpec(info.config)).size,
      maxChunkValues: EXCHANGE_CHUNK_VALUES,
      // Only K = 1 exchanges gradients; weight averaging (K > 1) stays float32 so small updates survive.
      gradientDtype: info.config.gradientPrecision === "bf16" && info.config.syncEvery === 1 ? "bf16" : "f32",
    };
  }

  private get r() {
    return this.info.replica;
  }

  private log(kind: EventKind, f: Partial<Omit<LogEvent, "kind" | "t" | "stage" | "run">> = {}, sev: Severity = "info") {
    this.deps.emit({ kind, sev, t: this.deps.now(), stage: this.r, run: this.info.runId, ...f });
  }

  // ---- lifecycle --------------------------------------------------------------------------

  /** Fit probe: one real training microbatch, then discard its gradients. Returns ms/microbatch. */
  async probe(): Promise<number> {
    const e = this.deps.engine, c = this.info.config;
    const t0 = this.deps.now();
    await this.trainMicrobatch(0, 0);
    await e.sync();
    const ms = Math.max(this.deps.now() - t0, 1e-3);
    await rehearseUpdate(e);
    this.log("info", { msg: "fit probe passed", durMs: ms, data: { params: this.ctx.paramCount, microbatchSize: c.microbatchSize } });
    return ms;
  }

  start(msPerMb: number[]): void {
    if (this.started) return;
    this.started = true;
    this.ms = msPerMb;
    this.log("run_start", { step: 0, msg: "data-parallel run started", data: { replicas: this.info.replicas, params: this.ctx.paramCount } });
    void this.run().catch((err) => this.fail(err));
  }

  stop(reason: string): void {
    if (this.stopped) return;
    this.stopped = true;
    this.log("cancel", { msg: `replica stopped: ${reason}` }, "warn");
    this.rejectAll(new StoppedError(reason));
    this.deps.onStopped?.();
  }

  private fail(err: unknown) {
    if (this.stopped || err instanceof StoppedError) return;
    const e = err instanceof Error ? err : new Error(String(err));
    this.stopped = true;
    this.log("error", { msg: e.message }, "error");
    this.rejectAll(e);
    this.deps.onError(e);
  }

  private rejectAll(e: Error) {
    for (const c of [...this.grads.values(), ...this.states.values(), ...this.rounds]) c.reject(e);
  }

  private async run(): Promise<void> {
    const steps = this.info.config.steps;
    for (; this.step < steps; this.step++) {
      if (this.stopped) return;
      await this.trainStep(this.step);
    }
    const final = await this.finalRound();
    if (this.stopped) return;
    this.log("run_end", { step: steps, msg: "run complete" });
    this.deps.onFinished(final);
  }

  // ---- one step ---------------------------------------------------------------------------

  private async trainMicrobatch(step: number, mb: number): Promise<number> {
    const c = this.info.config, e = this.deps.engine;
    const batch = this.corpus.sampleBatch(c.seed, step, mb, c.microbatchSize, c.model.seqLen);
    const input = "features" in batch ? e.inputActivation(batch.features) : e.inputIds(batch.ids);
    const { lossSum } = e.forwardLossBackward(input, batch.targets, 1 / tokensPerStep(c));
    const loss = await lossSum;
    e.free(input);
    return loss;
  }

  private async trainStep(step: number): Promise<void> {
    const c = this.info.config, e = this.deps.engine, start = this.deps.now();
    const localSgd = c.syncEvery > 1;
    const [mbStart, mbEnd] = allocateMicrobatches(c.microbatches, this.ms)[this.r];
    let lossSum = 0;
    for (let mb = mbStart; mb < mbEnd; mb++) lossSum += await this.trainMicrobatch(step, mb);
    // Every replica holds identical weights, so all diverge together; saying so beats each
    // receiver rejecting a peer's NaN loss as a bad frame and blaming that peer.
    if (!Number.isFinite(lossSum)) throw new DivergedError(step);
    await e.sync();
    const computeMs = this.deps.now() - start;
    // Between swaps weights legitimately differ, so drift checks only make sense when K = 1.
    const checksum = !localSgd && step % this.interval === this.interval - 1 ? await e.checksum() : undefined;
    if (localSgd) e.optimizerUpdate(); // local Adam step; the swap below averages the results
    const syncStart = this.deps.now();
    const meta = { msPerMb: computeMs / (mbEnd - mbStart), lossSum, checksum };
    const { metas, bytesSent, transferMs } = this.exchangesAt(step) ? await this.exchange(step, meta) : { metas: null, bytesSent: 0, transferMs: 0 };
    const syncMs = this.deps.now() - syncStart;
    if (!localSgd) e.optimizerUpdate();
    await e.sync();
    this.grads.delete(step);
    if (metas) this.ms = metas.map((m) => m.msPerMb);
    if (checksum && metas) await this.checkDrift(step, metas.map((m) => m.checksum!));
    // Without an exchange only this replica's share is known, so report its own mean loss.
    const ownTokens = (mbEnd - mbStart) * c.microbatchSize * c.model.seqLen;
    const loss = metas ? metas.reduce((a, m) => a + m.lossSum, 0) / tokensPerStep(c) : lossSum / ownTokens;
    const wallMs = this.deps.now() - start;
    this.log("throughput", { step, data: { tokensPerSec: tokensPerStep(c) / (wallMs / 1000), computeMs, syncMs } });
    if (this.r === 0) this.log("loss", { step, data: { loss } });
    await this.deps.onStep({
      step, stage: this.r, computeMs, waitMs: Math.max(0, syncMs - transferMs), transferMs, wallMs, bytesSent,
      bytesRecv: this.takeBytesRecv(), syncMs, resyncs: this.resyncs, mbStart, mbEnd, ...(this.r === 0 ? { loss } : {}),
    });
  }

  /** K = 1 exchanges gradients every step; K > 1 averages weights every K-th step and on the last. */
  private exchangesAt(step: number): boolean {
    const c = this.info.config;
    return c.syncEvery === 1 || (step + 1) % c.syncEvery === 0 || step === c.steps - 1;
  }

  /** The latest step a peer may already be sending: our next exchange step after this one. */
  private aheadLimit(): number {
    let s = this.step + 1;
    while (s < this.info.config.steps - 1 && !this.exchangesAt(s)) s++;
    return s;
  }

  private get sendsBf16(): boolean {
    return this.ctx.gradientDtype === "bf16" && this.peers.length > 0;
  }

  private takeBytesRecv() {
    const n = this.bytesRecv;
    this.bytesRecv = 0;
    return n;
  }

  private async exchange(step: number, meta: ReplicaMeta) {
    const col = this.gradCollector(step);
    const total = this.ctx.paramCount;
    const source = this.info.config.syncEvery > 1 ? this.ownWeights() : this.deps.engine.readGradients();
    let bytesSent = 0, transferMs = 0;
    for await (const { chunk, offset, data } of chunked(source)) {
      if (this.stopped) throw new StoppedError("stopped");
      // Round our own copy too: every replica then sums identical values and stays bit-identical.
      if (this.sendsBf16) roundToBf16(data);
      const t0 = this.deps.now();
      const extras = chunk === 0 ? { msPerMb: meta.msPerMb, lossSum: meta.lossSum, ...(meta.checksum ? { checksum: Array.from(meta.checksum) } : {}) } : {};
      bytesSent += this.sendChunk("param_grad", step, chunk, chunkCount(total), offset, total, data, extras);
      transferMs += this.deps.now() - t0;
      col.add(this.r, chunk, data, chunk === 0 ? meta : undefined);
    }
    return { metas: await col.done, bytesSent, transferMs };
  }

  /** The weights part of readState() (layout: weights, Adam m, Adam v), without reading m and v. */
  private async *ownWeights(): AsyncGenerator<Float32Array> {
    let left = this.ctx.paramCount;
    for await (const part of this.deps.engine.readState()) {
      yield part.subarray(0, Math.min(left, part.length));
      left -= part.length;
      if (left <= 0) return;
    }
  }

  // ---- drift ------------------------------------------------------------------------------

  private async checkDrift(step: number, checksums: Float32Array[]) {
    const drifted = firstDisagreeing(checksums);
    if (drifted === null) return;
    this.log("info", { step, msg: `replica ${drifted} drifted from replica 0; resyncing from replica 0`, data: { drifted } }, "warn");
    await this.resync(step);
  }

  private async resync(step: number) {
    this.resyncs++;
    const total = 3 * this.ctx.paramCount;
    if (this.r === 0) {
      for await (const { chunk, offset, data } of chunked(this.deps.engine.readState())) this.sendChunk("weights_sync", step, chunk, chunkCount(total), offset, total, data, {});
      return;
    }
    await this.stateCollector(step).activate();
    this.states.delete(step);
  }

  /** After the last update: every replica must hold the same weights, with one resync allowed. */
  private async finalRound(): Promise<Float32Array> {
    const steps = this.info.config.steps;
    for (let attempt = 0; ; attempt++) {
      const mine = await this.deps.engine.checksum();
      this.sendChunk("checksum", steps, 0, 1, 0, this.ctx.tensorCount, mine, {});
      const round = this.checksumRound(attempt);
      round.add(this.r, mine);
      const drifted = firstDisagreeing(await round.done);
      if (drifted === null) return mine;
      if (attempt === 1) throw new Error(`divergence: replica ${drifted} still differs from replica 0 after a resync`);
      this.log("info", { step: steps, msg: `final check: replica ${drifted} differs; resyncing`, data: { drifted } }, "warn");
      await this.resync(steps);
    }
  }

  // ---- transport --------------------------------------------------------------------------

  private sendChunk(type: ExchangeType, step: number, chunk: number, chunks: number, offset: number, totalValues: number, data: Float32Array, extras: Partial<ExchangeHeader>): number {
    if (!this.peers.length) return 0;
    const base: ExchangeHeader = { runId: this.info.runId, step, type, msgId: makeExchangeMsgId(this.info.runId, step, type, this.r, chunk), dtype: type === "param_grad" && this.sendsBf16 ? "bf16" : "f32", srcStage: this.r, dstStage: RELAY_FANOUT, chunk, chunks, offset, totalValues, ...extras };
    const relay = this.peers.filter((p) => this.deps.route(p) === "relay");
    const direct = this.peers.filter((p) => this.deps.route(p) === "direct");
    if (relay.length) this.deps.send({ ...base, dstStage: RELAY_FANOUT, relayTo: relay }, data);
    for (const p of direct) this.deps.send({ ...base, dstStage: p }, data);
    const bytes = base.dtype === "bf16" ? data.length * 2 : data.byteLength;
    return bytes * (direct.length + (relay.length ? 1 : 0));
  }

  /** Called by the transport for every exchange frame addressed to this replica. */
  receive(h: ExchangeHeader, payload: Float32Array): void {
    if (this.stopped) return;
    const err = validateExchangeHeader(h, payload.length, this.ctx) ?? this.routeError(h);
    if (err) return this.rejectFrame(h, err);
    this.bytesRecv += payload.byteLength;
    try {
      if (h.type === "param_grad") this.receiveGradient(h, payload);
      else if (h.type === "weights_sync") this.stateCollector(h.step).add(h.offset, payload);
      else this.receiveChecksum(h.srcStage, payload);
    } catch (e) {
      if (e instanceof StoppedError) return;
      this.rejectFrame(h, e instanceof Error ? e.message : String(e));
    }
  }

  private rejectFrame(h: ExchangeHeader, reason: string) {
    const message = `rejected frame ${h.msgId}: ${reason}`;
    this.fail(this.peers.includes(h.srcStage) ? new PeerFrameError(h.srcStage, message) : new Error(message));
  }

  private routeError(h: ExchangeHeader): string | null {
    const forMe = h.dstStage === RELAY_FANOUT ? h.relayTo!.includes(this.r) : h.dstStage === this.r;
    if (!forMe) return "frame is not addressed to this replica";
    if (h.type === "weights_sync" && h.srcStage !== 0) return "only replica 0 may send weights_sync";
    return null;
  }

  private receiveGradient(h: ExchangeHeader, payload: Float32Array) {
    if (h.step < this.step) throw new Error(`stale gradient for step ${h.step} (now at ${this.step})`);
    if (h.step > this.aheadLimit()) throw new Error(`gradient for step ${h.step} is more than one exchange ahead of step ${this.step}`);
    if (h.step > this.step && h.chunk === 0) this.log("queue", { step: h.step, msg: `queued step ${h.step} gradient from replica ${h.srcStage}` });
    const meta = h.chunk === 0 ? { msPerMb: h.msPerMb!, lossSum: h.lossSum!, checksum: h.checksum ? Float32Array.from(h.checksum) : undefined } : undefined;
    this.gradCollector(h.step).add(h.srcStage, h.chunk, payload, meta);
  }

  private receiveChecksum(src: number, payload: Float32Array) {
    let attempt = 0;
    while (this.rounds[attempt]?.has(src)) attempt++;
    if (attempt > 1) throw new Error(`replica ${src} sent more than two final checksums`);
    this.checksumRound(attempt).add(src, payload);
  }

  private gradCollector(step: number): GradientCollector {
    let c = this.grads.get(step);
    if (!c) this.grads.set(step, (c = new GradientCollector(this.ctx.paramCount, this.info.replicas, (offset, sum) => this.applySum(offset, sum))));
    return c;
  }

  /** K = 1: the summed gradient. K > 1: summed weights, divided into the average every replica adopts. */
  private applySum(offset: number, sum: Float32Array) {
    if (this.info.config.syncEvery === 1) return this.deps.engine.writeGradientSlice(offset, sum);
    const R = this.info.replicas;
    this.deps.engine.writeStateSlice(offset, sum.map((v) => v / R));
  }

  private stateCollector(step: number): StateCollector {
    let c = this.states.get(step);
    if (!c) this.states.set(step, (c = new StateCollector(3 * this.ctx.paramCount, (offset, data) => this.deps.engine.writeStateSlice(offset, data))));
    return c;
  }

  private checksumRound(attempt: number): ChecksumCollector {
    return (this.rounds[attempt] ??= new ChecksumCollector(this.info.replicas));
  }
}
