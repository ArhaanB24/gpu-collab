/**
 * Dedicated worker that owns the WebGPU device (driven through TF.js) and the run's runtime
 * (pipeline stage or data-parallel replica), so GPU work and readbacks never block the UI thread.
 * Network and storage stay on the main thread; tensors cross the boundary as transferred buffers.
 */
import { DeviceLogger } from "@/lib/logging/deviceLogger";
import { StageRuntime } from "@/lib/train/stageRuntime";
import { PrepareMessage, FromWorker, Route, ToWorker } from "@/lib/train/workerProtocol";
import { GpuCaps, requestGpu } from "@/lib/train/webgpuBackend";
import { StageEngine } from "@/lib/train/engine";
import { createTfEngine } from "@/lib/train/tfjs/tfStageEngine";
import { installTfWebgpu, releaseGpuMemory } from "@/lib/train/tfjs/tfWebgpu";
import { buildWeightsFile } from "@/lib/train/weightsFile";
import { ProbeGpuErrors, classifyProbeError, doesNotFitMessage, probeStage } from "@/lib/train/fitProbe";
import { DataParallelRuntime, DivergedError, PeerFrameError, replicaSpec } from "@/lib/train/data/dataParallelRuntime";
import { RELAY_FANOUT, decodeFrame, encodeFrame, isExchangeHeader } from "@/lib/protocol/frames";
import { serialQueue } from "@/lib/train/serialQueue";

declare const self: DedicatedWorkerGlobalScope;

const post = (m: FromWorker, transfer: Transferable[] = []) => self.postMessage(m, transfer);

let logger: DeviceLogger;
let device: GPUDevice | null = null;
let caps: GpuCaps | null = null;
let engine: StageEngine | null = null;
let stage: StageRuntime | null = null;
let replica: DataParallelRuntime | null = null;
let routes: Record<number, Route> = {};
let runId = "";
/** While probing, GPU out-of-memory means "does not fit", not "this GPU is broken". */
const probeErrors = new ProbeGpuErrors();

async function initGpu(deviceId: string) {
  logger = new DeviceLogger(deviceId, (events) => post({ t: "events", events }));
  logger.startFlushing();
  logger.info("gpu_init", "requesting WebGPU adapter");
  try {
    if (!("gpu" in navigator)) throw new Error("WebGPU is not available in this browser");
    const got = await requestGpu(navigator.gpu);
    device = got.device;
    caps = got.caps;
    await installTfWebgpu(device);
    watchDevice(device);
    logger.info("gpu_caps", "WebGPU ready", { data: { ...caps, features: caps.features.length } });
    post({ t: "gpuReady", caps });
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    logger.info("gpu_error", message, {}, "error");
    post({ t: "gpuError", message });
  }
}

function watchDevice(d: GPUDevice) {
  d.lost.then((info) => {
    logger.info("gpu_error", `GPU device lost: ${info.reason} ${info.message}`, {}, "error");
    post({ t: "gpuError", message: `device lost (${info.reason}): ${info.message}` });
  });
  d.addEventListener("uncapturederror", (ev) => {
    const error = (ev as GPUUncapturedErrorEvent).error;
    const outOfMemory = typeof GPUOutOfMemoryError !== "undefined" && error instanceof GPUOutOfMemoryError;
    if (probeErrors.capture(error.message, outOfMemory)) return;
    logger.info("gpu_error", error.message, {}, "error");
    post({ t: "gpuError", message: error.message });
  });
}

function sendFrame(buffer: ArrayBuffer, to: number | "relay") {
  post({ t: "frame", buffer, to }, [buffer]);
}

function weightsFile(msg: PrepareMessage, weights: Map<string, Float32Array>) {
  const spec = msg.mode === "pipeline" ? msg.spec : replicaSpec(msg.config);
  return buildWeightsFile(runId, msg.config, spec, weights);
}

function createStage(msg: Extract<PrepareMessage, { mode: "pipeline" }>, e: StageEngine): StageRuntime {
  return new StageRuntime(
    {
      engine: e,
      send: (header, payload) => sendFrame(encodeFrame(header, payload), "relay"),
      emit: logger.emit,
      now: () => performance.now(),
      onStep: (stats) => post({ t: "stepStats", runId, stats }),
      onFinished: (weights) => {
        const file = weightsFile(msg, weights);
        post({ t: "finished", runId, weights: file }, file.parts);
      },
      onError: (err) => post({ t: "runError", runId, message: err.message }),
    },
    { runId: msg.runId, config: msg.config, spec: msg.spec },
  );
}

function createReplica(msg: Extract<PrepareMessage, { mode: "data" }>, e: StageEngine): DataParallelRuntime {
  return new DataParallelRuntime(
    {
      engine: e,
      send: (h, payload) => sendFrame(encodeFrame(h, payload), h.dstStage === RELAY_FANOUT ? "relay" : h.dstStage),
      route: (peer) => routes[peer] ?? "relay",
      emit: logger.emit,
      now: () => performance.now(),
      onStep: (stats) => post({ t: "stepStats", runId, stats }),
      onFinished: async (checksum) => {
        const file = weightsFile(msg, await e.weights());
        post({ t: "finished", runId, weights: file, checksum: Array.from(checksum) }, file.parts);
      },
      onError: (err) => post({ t: "runError", runId, message: err.message, ...runErrorCode(err) }),
    },
    { runId: msg.runId, config: msg.config, replica: msg.replica, replicas: msg.replicas },
  );
}

function runErrorCode(err: Error) {
  if (err instanceof DivergedError) return { code: "diverged" as const };
  if (err instanceof PeerFrameError) return { code: "peer_violation" as const, peer: err.peer };
  return {};
}

/** Builds the engine and runtime, then proves the share fits by training one microbatch. */
async function prepare(msg: PrepareMessage) {
  if (!device) throw new Error("GPU not initialised");
  runId = msg.runId;
  stopRuntimes("superseded by a new run");
  engine?.dispose();
  engine = null;
  await releaseGpuMemory(device);
  const spec = msg.mode === "pipeline" ? msg.spec : replicaSpec(msg.config);
  probeErrors.begin();
  try {
    engine = await createTfEngine({ config: msg.config, spec }, "webgpu");
    let msPerMb: number;
    if (msg.mode === "pipeline") {
      stage = createStage(msg, engine);
      await stage.init();
      msPerMb = await probeStage(engine, msg.config, spec);
    } else {
      replica = createReplica(msg, engine);
      msPerMb = await replica.probe();
    }
    // shortcut: waiting for submitted work narrows, but WebGPU does not promise to close, the window
    // for a late uncaptured error to arrive after the probe; a late one is reported as a GPU error.
    await device.queue.onSubmittedWorkDone();
    probeErrors.end();
    post({ t: "stageReady", runId: msg.runId, msPerMb });
  } catch (e) {
    const code = classifyProbeError(e, probeErrors.sawOom);
    const message = code === "does_not_fit" ? doesNotFitMessage(msg.config, spec, caps?.description || caps?.vendor || "") : e instanceof Error ? e.message : String(e);
    logger.info("gpu_error", message, { data: { code } }, "error");
    post({ t: "runError", runId: msg.runId, message, code });
  } finally {
    probeErrors.stop();
  }
}

function stopRuntimes(reason: string) {
  stage?.stop(reason);
  replica?.stop(reason);
  stage = null;
  replica = null;
}

function onFrame(buffer: ArrayBuffer) {
  const { header, payload } = decodeFrame(buffer);
  if (isExchangeHeader(header)) {
    if (!replica) throw new Error(`unexpected ${header.type} frame outside a data-parallel run`);
    replica.receive(header, payload);
  } else {
    if (!stage) throw new Error(`unexpected ${header.type} frame outside a pipeline run`);
    stage.receive(header, payload);
  }
}

const enqueue = serialQueue((e) => {
  const message = e instanceof Error ? e.message : String(e);
  logger?.info("error", message, {}, "error");
  post({ t: "runError", runId, message });
});

self.onmessage = (ev: MessageEvent<ToWorker>) => enqueue(() => handle(ev.data));

async function handle(msg: ToWorker) {
  if (msg.t === "initGpu") await initGpu(msg.deviceId);
  else if (msg.t === "prepare") await prepare(msg);
  else if (msg.t === "go") {
    routes = msg.routes ?? {};
    stage?.start();
    replica?.start(msg.msPerMb ?? []);
  } else if (msg.t === "frame") onFrame(msg.buffer);
  else if (msg.t === "stop") stopRuntimes(msg.reason);
  else if (msg.t === "release") {
    stopRuntimes("released");
    logger?.stop();
    engine?.dispose();
    engine = null;
    device?.destroy();
    device = null;
  }
}
