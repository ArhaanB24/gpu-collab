/**
 * Structured log event schema. Events are allow-listed and primitive-only by construction
 * (see sanitizeEvent) so tensors, weights, room secrets and training text cannot leak
 * into local logs or host telemetry even through a careless call site.
 */
export type Severity = "debug" | "info" | "warn" | "error";

export type EventKind =
  | "gpu_init" | "gpu_caps" | "gpu_error" | "plan" | "run_start" | "run_end"
  | "fwd_start" | "fwd_end" | "bwd_start" | "bwd_end" | "loss" | "optimizer"
  | "tensor_send" | "tensor_recv" | "queue" | "wait" | "throughput"
  | "timeout" | "disconnect" | "cancel" | "stop" | "error" | "clock" | "info";

export type Primitive = string | number | boolean | null;

export interface LogEvent {
  /** Per-device sequence number. */
  seq: number;
  /** Local monotonic ms (performance.now); only valid for differences on one device. */
  t: number;
  /** Local wall-clock ms estimate; shifted by the device clock offset on the host. */
  tWall: number;
  source: "device" | "coordinator";
  device: string;
  kind: EventKind;
  sev: Severity;
  stage?: number;
  run?: string;
  step?: number;
  mb?: number;
  msg?: string;
  durMs?: number;
  bytes?: number;
  shape?: number[];
  queue?: number;
  data?: Record<string, Primitive>;
  /** Added by the coordinator: tWall corrected into the coordinator's clock. */
  tShared?: number;
}

const FORBIDDEN_KEY = /secret|token|password|passphrase|weights?|tensor|payload|text|sample|^data$/i;
const TOP_KEYS = new Set(["seq", "t", "tWall", "source", "device", "kind", "sev", "stage", "run", "step", "mb", "msg", "durMs", "bytes", "shape", "queue", "data", "tShared"]);

export function sanitizeEvent(e: LogEvent): LogEvent {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(e)) if (TOP_KEYS.has(k)) out[k] = v;
  if (e.data) {
    const data: Record<string, Primitive> = {};
    for (const [k, v] of Object.entries(e.data)) {
      if (FORBIDDEN_KEY.test(k)) continue;
      if (v === null || ["number", "boolean"].includes(typeof v)) data[k] = v;
      else if (typeof v === "string") data[k] = v.slice(0, 200);
    }
    out.data = data;
  }
  if (Array.isArray(e.shape)) out.shape = e.shape.filter((n) => Number.isInteger(n)).slice(0, 8);
  return out as unknown as LogEvent;
}

export interface EventFilter {
  device?: string;
  stage?: number;
  run?: string;
  step?: number;
  mb?: number;
  kind?: EventKind;
  sev?: Severity;
  /** Minimum severity instead of an exact match. */
  minSev?: Severity;
  text?: string;
}

const SEV_RANK: Record<Severity, number> = { debug: 0, info: 1, warn: 2, error: 3 };

export function matchesFilter(e: LogEvent, f: EventFilter): boolean {
  if (f.device && e.device !== f.device) return false;
  if (f.stage !== undefined && e.stage !== f.stage) return false;
  if (f.run && e.run !== f.run) return false;
  if (f.step !== undefined && e.step !== f.step) return false;
  if (f.mb !== undefined && e.mb !== f.mb) return false;
  if (f.kind && e.kind !== f.kind) return false;
  if (f.sev && e.sev !== f.sev) return false;
  if (f.minSev && SEV_RANK[e.sev] < SEV_RANK[f.minSev]) return false;
  if (f.text && !JSON.stringify(e).toLowerCase().includes(f.text.toLowerCase())) return false;
  return true;
}

export function toJsonl(events: LogEvent[]): string {
  return events.map((e) => JSON.stringify(e)).join("\n") + (events.length ? "\n" : "");
}
