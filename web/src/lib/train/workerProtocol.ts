/** Message types between the main thread (network, storage, UI) and the GPU worker. */
import { RunConfig } from "./config";
import { StageSpec } from "./model";
import { StepStats } from "./stageRuntime";
import { GpuCaps } from "./webgpuBackend";
import { ProbeFailure } from "./fitProbe";
import { LogEvent } from "../logging/events";

export type Route = "direct" | "relay";

export type PrepareMessage =
  | { t: "prepare"; mode: "pipeline"; runId: string; config: RunConfig; spec: StageSpec }
  | { t: "prepare"; mode: "data"; runId: string; config: RunConfig; replica: number; replicas: number };

export type ToWorker =
  | { t: "initGpu"; deviceId: string }
  | PrepareMessage
  /** Data mode carries every replica's probe timing and this replica's route to each peer. */
  | { t: "go"; msPerMb?: number[]; routes?: Record<number, Route> }
  | { t: "frame"; buffer: ArrayBuffer }
  | { t: "stop"; reason: string }
  | { t: "release" };

export type FromWorker =
  | { t: "gpuReady"; caps: GpuCaps }
  | { t: "gpuError"; message: string }
  | { t: "events"; events: LogEvent[] }
  /** `to`: "relay" sends over the coordinator WebSocket; a number sends on that replica's data channel. */
  | { t: "frame"; buffer: ArrayBuffer; to: number | "relay" }
  | { t: "stageReady"; runId: string; msPerMb: number }
  | { t: "stepStats"; runId: string; stats: StepStats }
  | { t: "finished"; runId: string; weights: { fileName: string; parts: ArrayBuffer[] }; checksum?: number[] }
    /** `peer_violation`: replica `peer` sent a frame this replica rejected. */
  | { t: "runError"; runId: string; message: string; code?: ProbeFailure | "diverged" | "peer_violation"; peer?: number };
