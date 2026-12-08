/** Shapes of coordinator JSON messages as consumed by the UI. */
import { StageAssignment } from "../train/planner";
import { ModelConfig, Parallelism, RunConfig } from "../train/config";
import { Route } from "../train/workerProtocol";
import { StepStats } from "../train/stageRuntime";

export interface ParticipantInfo {
  id: string;
  name: string;
  host: boolean;
  ready: boolean;
  telemetry: boolean;
  stage: number | null;
  caps: Record<string, string | number | boolean>;
}

export interface Outcome {
  status: "complete" | "failed" | "stopped";
  runId: string;
  stage?: number | null;
  deviceId?: string | null;
  code?: string;
  message?: string;
}

export interface BenchmarkRun {
  runId: string;
  participants: number;
  status: string;
  complete: boolean;
  tokensPerStep: number;
  seqLen: number;
  steps: number;
  tokensPerSec?: number;
  meanStepMs?: number;
  stageStats?: { stage: number; deviceId: string; computeMs: number; transferMs: number; waitMs: number; busyMs: number; bytesSent: number; bytesRecv: number }[];
  limitingStage?: number | null;
  totalBytesPerStep?: number;
  firstLoss?: number | null;
  lastLoss?: number | null;
  sweepId?: string | null;
  mode?: Parallelism;
  /** Data mode's exchange setting, e.g. "bf16 gradients every step". */
  exchange?: string;
  meanSyncMs?: number;
  resyncs?: number;
  routes?: string;
}

/** Data mode: every device holds the whole model; the replica index fixes summation order. */
export interface ReplicaEntry {
  replica: number;
  deviceId: string;
}

export type PlanEntry = StageAssignment | ReplicaEntry;
export const isReplicaEntry = (e: PlanEntry): e is ReplicaEntry => "replica" in e;

export interface ConfigSummary {
  parallelism: Parallelism;
  paramCount: number;
  model: ModelConfig;
  steps: number;
  microbatches: number;
  microbatchSize: number;
  corpusChars: number;
  tokenization?: "character" | "bpe";
  corpusSha256: string;
}

export interface LobbyMessage {
  t: "lobby";
  roomId: string;
  state: "lobby" | "starting" | "running" | "complete" | "failed" | "stopped";
  participants: ParticipantInfo[];
  preview: PlanEntry[];
  /** What the host selected; the corpus text itself is never broadcast, only its size and hash. */
  config: ConfigSummary | null;
  run: { runId: string; mode: Parallelism; plan: PlanEntry[]; steps: number; completedSteps: number } | null;
  outcome: Outcome | null;
}

export type PlanMessage =
  | { t: "plan"; mode: "pipeline"; runId: string; config: RunConfig; plan: StageAssignment[]; stage: number }
  | { t: "plan"; mode: "data"; runId: string; config: RunConfig; replica: number; replicas: number; devices: string[] };

/** Data mode adds every replica's probe timing and the coordinator's settled route table. */
export interface GoMessage {
  t: "go";
  runId: string;
  msPerMb?: number[];
  routes?: Array<[number, number, Route]>;
}

export type { StepStats };
