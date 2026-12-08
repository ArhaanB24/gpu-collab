/**
 * Main-thread room client: owns the WebSocket, the GPU worker, local log storage and telemetry
 * upload, and exposes an observable snapshot for React. Separate from the UI so the training
 * hot path (worker) and the network never depend on component lifecycles.
 */
import { coordinatorOrigin } from "./links";
import { DeviceLogger } from "../logging/deviceLogger";
import { LogEvent, toJsonl } from "../logging/events";
import { appendEvents, trimOldest } from "../logging/idb";
import { RunConfig } from "../train/config";
import { FromWorker, ToWorker } from "../train/workerProtocol";
import { GpuCaps } from "../train/webgpuBackend";
import { BenchmarkRun, GoMessage, LobbyMessage, Outcome, PlanMessage } from "./types";
import { DataSession } from "./dataSession";
import { SignalKind } from "./peerLinks";
import { bestSample, ClockSample, sampleFromPong } from "./clockSync";

const LIVE_LOG_CAP = 5000;
const HOST_LOG_CAP = 30000;
const TELEMETRY_INTERVAL_MS = 1000;
const TELEMETRY_BUFFER_CAP = 5000;
const CLOCK_SAMPLES = 8;

export type Connection = "idle" | "connecting" | "open" | "closed" | "rejected";

export interface RoomSnapshot {
  connection: Connection;
  error: string | null;
  me: { id: string; host: boolean } | null;
  lobby: LobbyMessage | null;
  gpu: { status: "off" | "starting" | "ready" | "error"; caps?: GpuCaps; error?: string };
  telemetryOptIn: boolean;
  localLog: LogEvent[];
  hostLog: LogEvent[];
  losses: { step: number; loss: number }[];
  steps: { stage: number; step: number; loss?: number; wallMs: number; computeMs: number; waitMs: number; mbStart?: number; mbEnd?: number }[];
  outcome: Outcome | null;
  /** This device's weights from the last completed run (its stage, or the whole model in data mode); lost on tab close. */
  weights: { fileName: string; parts: ArrayBuffer[] } | null;
  benchmarks: BenchmarkRun[];
  clock: ClockSample | null;
}

export interface JoinParams {
  roomId: string;
  secret: string;
  name: string;
  hostToken?: string;
  diagnostics?: boolean;
}

function persistentClientId(): string {
  try {
    const key = "gpucollab.clientId";
    return localStorage.getItem(key) ?? (localStorage.setItem(key, crypto.randomUUID()), localStorage.getItem(key)!);
  } catch {
    return crypto.randomUUID();
  }
}

export class RoomClient {
  private ws: WebSocket | null = null;
  private worker: Worker | null = null;
  private listeners = new Set<() => void>();
  private snap: RoomSnapshot = {
    connection: "idle", error: null, me: null, lobby: null, gpu: { status: "off" }, telemetryOptIn: false,
    localLog: [], hostLog: [], losses: [], steps: [], outcome: null, weights: null, benchmarks: [], clock: null,
  };
  private recentRunEvents: LogEvent[] = [];
  private logger: DeviceLogger | null = null;
  private telemetryBuffer: LogEvent[] = [];
  private telemetryTimer: ReturnType<typeof setInterval> | null = null;
  private clockSamples: ClockSample[] = [];
  private pingTimes = new Map<number, number>();
  private currentRun: { runId: string; stage: number } | null = null;
  /** Present only during a data-parallel run. */
  private data: DataSession | null = null;
  private params!: JoinParams;
  private uploadedCorpus: string | null = null;
  private configQueue: Promise<void> = Promise.resolve();

  subscribe = (fn: () => void) => {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  };
  getSnapshot = () => this.snap;

  private set(patch: Partial<RoomSnapshot>) {
    this.snap = { ...this.snap, ...patch };
    this.listeners.forEach((l) => l());
  }

  // ---- connection ---------------------------------------------------------------------

  connect(params: JoinParams): void {
    this.uploadedCorpus = null;
    this.configQueue = Promise.resolve();
    this.params = params;
    this.set({ connection: "connecting", error: null });
    const ws = new WebSocket(`${coordinatorOrigin().replace(/^http/, "ws")}/ws/${params.roomId}`);
    ws.binaryType = "arraybuffer";
    this.ws = ws;
    ws.onopen = () => {
      ws.send(JSON.stringify({ t: "hello", secret: params.secret, name: params.name, clientId: persistentClientId(), hostToken: params.hostToken }));
      this.set({ connection: "open" });
    };
    ws.onmessage = (ev) => (typeof ev.data === "string" ? this.onJson(JSON.parse(ev.data)) : this.worker?.postMessage({ t: "frame", buffer: ev.data } satisfies ToWorker, [ev.data]));
    ws.onclose = (ev) => this.onClose(ev);
    ws.onerror = () => this.set({ error: "connection error" });
  }

  private onClose(ev: CloseEvent) {
    const rejected = ev.code >= 4000;
    this.local("disconnect", rejected ? `coordinator refused connection (${ev.code})` : "coordinator connection lost", rejected ? "warn" : "error");
    this.stopWorkerRun("disconnected from coordinator");
    this.closeData();
    this.set({ connection: rejected ? "rejected" : "closed" });
  }

  private send(msg: object) {
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(msg));
  }

  private local(kind: LogEvent["kind"], msg: string, sev: LogEvent["sev"] = "info", extra: Partial<LogEvent> = {}) {
    this.logger?.info(kind, msg, { ...(this.currentRun ? { run: this.currentRun.runId, stage: this.currentRun.stage } : {}), ...extra }, sev);
  }

  // ---- coordinator messages -----------------------------------------------------------

  private onJson(m: { t: string } & Record<string, unknown>) {
    const handlers: Record<string, (x: never) => void> = {
      progress: this.onProgress, welcome: this.onWelcome, lobby: this.onLobby, plan: this.onPlan, go: this.onGo, pong: this.onPong, rtc_signal: this.onRtcSignal,
      log: this.onHostLog, loss: this.onLoss, run_failed: this.onRunEnd, run_stopped: this.onRunEnd, run_complete: this.onComplete, error: this.onServerError,
    };
    handlers[m.t]?.(m as never);
  }

  private onWelcome = (m: { id: string; host: boolean }) => {
    this.set({ me: { id: m.id, host: m.host }, error: null });
    // A reconnect gets a new participant id; the old logger would keep flushing under the stale one.
    this.logger?.stop();
    this.logger = new DeviceLogger(m.id, (events) => this.ingest(events));
    this.logger.startFlushing();
    if (this.params.diagnostics) {
      this.local("info", `joined room as ${m.host ? "host" : "participant"}`);
      for (let i = 0; i < CLOCK_SAMPLES; i++) setTimeout(() => this.ping(), i * 150);
      this.telemetryTimer ??= setInterval(() => this.uploadTelemetry(), TELEMETRY_INTERVAL_MS);
    }
    // The coordinator treats a reconnect as a new participant, so a GPU that is still ready must say so again.
    if (this.snap.gpu.status === "ready") this.sendReady();
  };

  private onProgress = (m: { runId: string; completedSteps: number }) => {
    const lobby = this.snap.lobby;
    if (lobby?.run?.runId === m.runId && lobby.run) {
      this.set({ lobby: { ...lobby, run: { ...lobby.run, completedSteps: m.completedSteps } } });
    }
  };

  private onLobby = (m: LobbyMessage) => this.set({ lobby: m });

  private onPlan = (m: PlanMessage) => {
    this.closeData();
    this.recentRunEvents = [];
    if (m.mode === "data") return this.onDataPlan(m);
    const mine = m.plan[m.stage];
    this.currentRun = { runId: m.runId, stage: m.stage };
    this.set({ outcome: null, steps: [], losses: [], weights: null });
    this.local("plan", `assigned stage ${m.stage}/${m.plan.length}: blocks ${mine.blockStart}-${mine.blockEnd - 1}`, "info", {
      data: { stages: m.plan.length, blockStart: mine.blockStart, blockEnd: mine.blockEnd, hasEmbed: mine.hasEmbed, hasHead: mine.hasHead },
    });
    this.toWorker({ t: "prepare", mode: "pipeline", runId: m.runId, config: m.config, spec: { stage: m.stage, stages: m.plan.length, blockStart: mine.blockStart, blockEnd: mine.blockEnd } });
  };

  private onDataPlan(m: Extract<PlanMessage, { mode: "data" }>) {
    this.currentRun = { runId: m.runId, stage: m.replica };
    this.set({ outcome: null, steps: [], losses: [], weights: null });
    this.local("plan", `data parallel: replica ${m.replica + 1}/${m.replicas}, whole model`, "info", { data: { replicas: m.replicas } });
    this.data = new DataSession({
      runId: m.runId,
      me: m.replica,
      replicas: m.replicas,
      sendJson: (msg) => this.send(msg),
      toWorker: (msg, transfer) => this.toWorker(msg, transfer),
      log: (msg, sev = "info") => this.local("info", msg, sev),
      rtcDisabled: !!this.params.diagnostics && new URLSearchParams(location.search).get("rtc") === "off",
    });
    this.toWorker({ t: "prepare", mode: "data", runId: m.runId, config: m.config, replica: m.replica, replicas: m.replicas });
  }

  private onGo = (m: GoMessage) => (this.data ? this.data.onGo(m) : this.toWorker({ t: "go" }));

  private onRtcSignal = (m: { from: number; kind: SignalKind; payload: string }) => this.data?.onSignal(m.from, m.kind, m.payload);

  private closeData() {
    this.data?.close();
    this.data = null;
  }

  private onRunEnd = (m: Outcome & { t: string }) => {
    this.local(m.status === "failed" ? "error" : "stop", `run ${m.status}: ${m.message ?? ""}`, m.status === "failed" ? "error" : "warn", { data: { failedStage: m.stage ?? null, code: m.code ?? null } });
    this.stopWorkerRun(m.message ?? m.status);
    this.closeData();
    this.set({ outcome: m });
    this.currentRun = null;
    void this.refreshBenchmarks();
  };

  private onComplete = (m: { benchmark: BenchmarkRun | null }) => {
    this.closeData();
    this.set({ outcome: { status: "complete", runId: this.currentRun?.runId ?? "" }, benchmarks: this.params.diagnostics && m.benchmark ? [...this.snap.benchmarks.filter((b) => b.runId !== m.benchmark!.runId), m.benchmark] : this.snap.benchmarks });
    this.currentRun = null;
  };

  private onServerError = (m: { code: string; message: string }) => {
    this.local("error", `${m.code}: ${m.message}`, "warn");
    this.set({ error: m.message });
  };

  private onLoss = (m: { step: number; loss: number }) => this.set({ losses: [...this.snap.losses, { step: m.step, loss: m.loss }] });

  // The coordinator replays its log tail on every (re)join, so drop events the host already has.
  private onHostLog = (m: { events: LogEvent[] }) => {
    if (!this.params.diagnostics) return;
    const known = new Set(this.snap.hostLog.map(eventKey));
    const fresh = m.events.filter((e) => !known.has(eventKey(e)));
    if (fresh.length) this.set({ hostLog: [...this.snap.hostLog, ...fresh].slice(-HOST_LOG_CAP) });
  };

  // ---- clock --------------------------------------------------------------------------

  private ping() {
    const t0 = performance.timeOrigin + performance.now();
    this.pingTimes.set(t0, t0);
    this.send({ t: "ping", t0 });
  }

  private onPong = (m: { t0: number; ts: number }) => {
    const sent = this.pingTimes.get(m.t0);
    if (sent === undefined) return;
    this.pingTimes.delete(m.t0);
    this.clockSamples.push(sampleFromPong(sent, performance.timeOrigin + performance.now(), m.ts));
    const best = bestSample(this.clockSamples)!;
    this.set({ clock: best });
    this.send({ t: "clock", offsetMs: best.offsetMs, rttMs: best.rttMs });
  };

  // ---- worker / GPU -------------------------------------------------------------------

  private toWorker(m: ToWorker, transfer: Transferable[] = []) {
    this.worker?.postMessage(m, transfer);
  }

  /** Explicit GPU opt-in: nothing touches the GPU until the user calls this. */
  enableGpu(telemetry: boolean): void {
    if (this.worker || !this.snap.me) return;
    this.set({ gpu: { status: "starting" }, telemetryOptIn: telemetry });
    const worker = new Worker(new URL("../../workers/train.worker.ts", import.meta.url), { type: "module" });
    this.worker = worker;
    worker.onmessage = (ev: MessageEvent<FromWorker>) => this.onWorker(ev.data);
    worker.onerror = (ev) => this.onWorker({ t: "gpuError", message: ev.message });
    this.toWorker({ t: "initGpu", deviceId: this.snap.me.id });
  }

  private sendReady() {
    const caps = this.snap.gpu.caps;
    if (!caps) return;
    this.send({ t: "ready", telemetry: this.snap.telemetryOptIn, caps: { vendor: caps.vendor, architecture: caps.architecture, description: caps.description, maxBufferSize: caps.maxBufferSize } });
  }

  /** After a GPU error the worker is unusable; tear it down and request a fresh adapter. */
  retryGpu(): void {
    this.disableGpu();
    this.enableGpu(this.snap.telemetryOptIn);
  }

  disableGpu(): void {
    this.toWorker({ t: "release" });
    this.worker?.terminate();
    this.worker = null;
    this.send({ t: "unready" });
    this.set({ gpu: { status: "off" } });
  }

  setTelemetry(on: boolean): void {
    this.set({ telemetryOptIn: on });
    this.send({ t: "telemetry_opt", on });
  }

  private onWorker(m: FromWorker) {
    if (m.t === "gpuReady") {
      this.set({ gpu: { status: "ready", caps: m.caps } });
      this.sendReady();
    } else if (m.t === "gpuError") {
      this.set({ gpu: { status: "error", error: m.message } });
      this.send({ t: "gpu_error", runId: this.currentRun?.runId, message: m.message });
    } else if (m.t === "events") this.ingest(m.events);
    else if (m.t === "frame") this.routeFrame(m.buffer, m.to);
    else if (m.t === "stageReady") void (this.data ? this.data.onStageReady(m.msPerMb) : this.send({ t: "stage_ready", runId: m.runId, msPerMb: m.msPerMb }));
    else if (m.t === "stepStats") this.onStepStats(m);
    else if (m.t === "finished") {
      this.set({ weights: m.weights });
      this.send({ t: "finished", runId: m.runId, checksum: m.checksum });
    }
    else if (m.t === "runError" && m.code === "peer_violation") {
      this.send({ t: "peer_lost", runId: m.runId, peer: m.peer, reason: m.message });
    } else if (m.t === "runError") {
      this.send({ t: "gpu_error", runId: m.runId, message: m.message, code: m.code });
      this.set({ error: m.message });
    }
  }

  private routeFrame(buffer: ArrayBuffer, to: number | "relay") {
    if (to === "relay") {
      if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(buffer);
    } else this.data?.sendDirect(to, buffer);
  }

  private onStepStats(m: Extract<FromWorker, { t: "stepStats" }>) {
    this.send({ t: "step_stats", runId: m.runId, stats: m.stats });
    this.data?.onStep(m.stats.step);
    const { stage, step, loss, wallMs, computeMs, waitMs } = m.stats;
    const { mbStart, mbEnd } = m.stats as { mbStart?: number; mbEnd?: number };
    this.set({ steps: [...this.snap.steps, { stage, step, loss, wallMs, computeMs, waitMs, mbStart, mbEnd }].slice(-500) });
  }

  stop(): void {
    this.local("stop", "Stop pressed on this device", "warn");
    this.send({ t: "stop" });
    this.stopWorkerRun("stopped by local user");
  }

  private stopWorkerRun(reason: string) {
    this.toWorker({ t: "stop", reason });
  }

  // ---- logging ------------------------------------------------------------------------

  deviceRunLog(runId: string): string {
    this.logger?.flush();
    const events = this.params.diagnostics ? this.snap.localLog : this.recentRunEvents;
    return toJsonl(events.filter(e => e.run === runId).sort((a, b) => a.tWall - b.tWall));
  }

  private ingest(events: LogEvent[]) {
    if (!this.params.diagnostics) {
      const runId = this.currentRun?.runId ?? this.snap.outcome?.runId;
      if (runId) {
        for (const event of events) if (event.run === runId) this.recentRunEvents.push(event);
        if (this.recentRunEvents.length > LIVE_LOG_CAP) {
          this.recentRunEvents.splice(0, this.recentRunEvents.length - LIVE_LOG_CAP);
        }
      }
      return;
    }
    this.set({ localLog: [...this.snap.localLog, ...events].slice(-LIVE_LOG_CAP) });
    void appendEvents(events).then(() => (Math.random() < 0.02 ? trimOldest() : undefined)).catch(() => undefined);
    if (this.snap.telemetryOptIn) this.telemetryBuffer = [...this.telemetryBuffer, ...events].slice(-TELEMETRY_BUFFER_CAP);
  }

  private uploadTelemetry() {
    if (!this.snap.telemetryOptIn || !this.telemetryBuffer.length || this.ws?.readyState !== WebSocket.OPEN) return;
    const batch = this.telemetryBuffer.slice(0, 400);
    this.telemetryBuffer = this.telemetryBuffer.slice(batch.length);
    this.send({ t: "telemetry", events: batch });
  }

  // ---- host actions -------------------------------------------------------------------

  private sendConfig(t: "set_config" | "start" | "sweep", config: RunConfig) {
    const ws = this.ws;
    if (!ws) return;
    this.configQueue = this.configQueue
      .then(() => this.uploadConfig(ws, t, config))
      .catch(() => this.set({ error: "Could not upload the training configuration. Reconnect and try again." }));
  }

  private async uploadConfig(ws: WebSocket, t: string, config: RunConfig) {
    if (ws !== this.ws || ws.readyState !== WebSocket.OPEN) return;
    const { corpus, ...settings } = config;
    const chunkSize = 64 * 1024;
    if (corpus.length <= chunkSize) {
      this.send({ t, config });
      return;
    }
    if (this.uploadedCorpus !== corpus) {
      for (let start = 0; start < corpus.length;) {
        while (ws.bufferedAmount > 1024 * 1024) {
          if (ws !== this.ws || ws.readyState !== WebSocket.OPEN) return;
          await new Promise((resolve) => setTimeout(resolve, 20));
        }
        if (ws !== this.ws || ws.readyState !== WebSocket.OPEN) return;
        let end = Math.min(start + chunkSize, corpus.length);
        // Keep astral Unicode characters intact across JSON messages.
        const last = corpus.charCodeAt(end - 1);
        if (end < corpus.length && last >= 0xd800 && last <= 0xdbff) end--;
        this.send({ t: "corpus_chunk", first: start === 0, text: corpus.slice(start, end) });
        start = end;
      }
      this.uploadedCorpus = corpus;
    }
    this.send({ t, config: settings, uploadedCorpus: true });
  }

  setConfig(config: RunConfig): void {
    this.set({ error: null });
    this.sendConfig("set_config", config);
  }

  startRun(config: RunConfig): void {
    this.set({ error: null });
    this.sendConfig("start", config);
  }

  startSweep(config: RunConfig): void {
    if (!this.params.diagnostics) return;
    this.set({ error: null });
    this.sendConfig("sweep", config);
  }

  async refreshBenchmarks(): Promise<void> {
    if (!this.params.diagnostics) return;
    try {
      const res = await fetch(`${coordinatorOrigin()}/api/rooms/${this.params.roomId}/benchmarks`, {
        headers: { "x-room-secret": this.params.secret, ...(this.params.hostToken ? { "x-host-token": this.params.hostToken } : {}) },
      });
      if (res.ok) this.set({ benchmarks: (await res.json()).runs });
    } catch {
      // Benchmarks are re-fetched on the next run end; a failed fetch is not fatal.
    }
  }

  async downloadCombinedLog(): Promise<string> {
    const res = await fetch(`${coordinatorOrigin()}/api/rooms/${this.params.roomId}/log.jsonl`, { headers: { "x-host-token": this.params.hostToken ?? "" } });
    if (!res.ok) throw new Error(`log export failed (${res.status})`);
    return res.text();
  }

  close(): void {
    this.logger?.stop();
    if (this.telemetryTimer) clearInterval(this.telemetryTimer);
    this.worker?.terminate();
    this.ws?.close();
  }
}

const eventKey = (e: LogEvent) => `${e.source}:${e.device}:${e.seq}:${e.t}`;
