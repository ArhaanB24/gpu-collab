/**
 * Turns the combined event stream into lanes, spans and transfer arrows for the microbatch
 * timeline. Pure and separate from the React view so it can be unit-tested.
 *
 * Time axis: tShared (device wall clock corrected by the coordinator's measured offset).
 * Span lengths use each device's own monotonic durations, never cross-device subtraction.
 */
import { LogEvent } from "./events";

export type SpanKind = "fwd" | "bwd" | "fused" | "wait" | "optimizer";

export interface Span { device: string; stage: number; kind: SpanKind; start: number; end: number; step?: number; mb?: number; reason?: string }
export interface Arrow { msgId: string; type: "activation" | "gradient"; fromDevice: string; toDevice: string; fromT: number; toT: number; step: number; mb: number; bytes: number }
export interface Timeline { lanes: { device: string; stage: number }[]; spans: Span[]; arrows: Arrow[]; t0: number; t1: number }

const time = (e: LogEvent) => e.tShared ?? e.tWall;

export function buildTimeline(events: LogEvent[], runId?: string): Timeline {
  const evs = events.filter((e) => e.source === "device" && (!runId || e.run === runId) && e.stage !== undefined);
  const stageOf = new Map<string, number>();
  for (const e of evs) stageOf.set(e.device, e.stage!);

  const spans: Span[] = [];
  const sends = new Map<string, LogEvent>();
  const arrows: Arrow[] = [];
  const add = (e: LogEvent, kind: SpanKind, reason?: string) => {
    if (e.durMs === undefined) return;
    spans.push({ device: e.device, stage: e.stage!, kind, start: time(e) - e.durMs, end: time(e), step: e.step, mb: e.mb, reason });
  };

  const ordered = [...evs].sort((a, b) => time(a) - time(b));
  for (const e of ordered) {
    if (e.kind === "fwd_end") add(e, "fwd");
    else if (e.kind === "bwd_end") add(e, e.data?.fused ? "fused" : "bwd");
    else if (e.kind === "wait") add(e, "wait", e.msg);
    else if (e.kind === "optimizer") add(e, "optimizer");
    else if (e.kind === "tensor_send" && e.msg) sends.set(e.msg, e);
    else if (e.kind === "tensor_recv" && e.msg) {
      const s = sends.get(e.msg);
      if (s) arrows.push({ msgId: e.msg, type: e.data?.type === "gradient" ? "gradient" : "activation", fromDevice: s.device, toDevice: e.device, fromT: time(s), toT: time(e), step: e.step ?? 0, mb: e.mb ?? 0, bytes: e.bytes ?? 0 });
    }
  }
  // A recv can be stamped before its send on skewed clocks; match those after the fact.
  const matched = new Set(arrows.map((a) => a.msgId));
  for (const e of ordered) {
    const s = e.kind === "tensor_recv" && e.msg && !matched.has(e.msg) ? sends.get(e.msg) : undefined;
    if (s && e.msg) arrows.push({ msgId: e.msg, type: e.data?.type === "gradient" ? "gradient" : "activation", fromDevice: s.device, toDevice: e.device, fromT: time(s), toT: time(e), step: e.step ?? 0, mb: e.mb ?? 0, bytes: e.bytes ?? 0 });
  }

  const lanes = [...stageOf].map(([device, stage]) => ({ device, stage })).sort((a, b) => a.stage - b.stage);
  const all = spans.flatMap((s) => [s.start, s.end]);
  return { lanes, spans, arrows, t0: all.length ? Math.min(...all) : 0, t1: all.length ? Math.max(...all) : 1 };
}
