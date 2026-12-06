"use client";

/**
 * Per-microbatch timeline: one lane per device. Selecting microbatch A highlights its spans,
 * draws its activation arrows forward and gradient arrows back, and leaves other microbatches
 * dimmed so overlap and waiting (hatched grey) remain visible.
 */
import { useMemo, useState } from "react";
import { LogEvent } from "@/lib/logging/events";
import { Span, buildTimeline } from "@/lib/logging/timeline";

const COLORS: Record<Span["kind"], string> = { fwd: "#6366f1", bwd: "#14b8a6", fused: "#a855f7", wait: "#64748b", optimizer: "#f59e0b" };
const LANE_H = 44, LEFT = 110, WIDTH = 900;

export function Timeline({ events }: { events: LogEvent[] }) {
  const runs = useMemo(() => [...new Set(events.filter((e) => e.run).map((e) => e.run!))], [events]);
  const [run, setRun] = useState<string>("");
  const activeRun = run || runs[runs.length - 1];
  const tl = useMemo(() => buildTimeline(events, activeRun), [events, activeRun]);
  const steps = useMemo(() => [...new Set(tl.spans.map((s) => s.step).filter((s) => s !== undefined))] as number[], [tl]);
  const [step, setStep] = useState<number | null>(null);
  const [mb, setMb] = useState<number | null>(0);
  const curStep = step ?? steps[0];
  const stepSpans = tl.spans.filter((s) => s.step === curStep);
  const mbs = [...new Set(stepSpans.map((s) => s.mb).filter((m) => m !== undefined))].sort((a, b) => a! - b!) as number[];
  const t0 = stepSpans.length ? Math.min(...stepSpans.map((s) => s.start)) : tl.t0;
  const t1 = stepSpans.length ? Math.max(...stepSpans.map((s) => s.end)) : tl.t1;
  const x = (t: number) => LEFT + ((t - t0) / Math.max(t1 - t0, 1)) * (WIDTH - LEFT - 10);
  const laneY = (device: string) => 20 + tl.lanes.findIndex((l) => l.device === device) * LANE_H;
  const arrows = tl.arrows.filter((a) => a.step === curStep && a.mb === mb);
  const height = 30 + tl.lanes.length * LANE_H;

  return (
    <section className="panel space-y-3" data-testid="timeline">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="mr-2 font-medium">Microbatch timeline</h2>
        <select className="input" value={activeRun ?? ""} onChange={(e) => setRun(e.target.value)}>{runs.map((r) => <option key={r}>{r}</option>)}</select>
        <label className="text-sm">step <select className="input" value={curStep ?? ""} onChange={(e) => setStep(Number(e.target.value))}>{steps.map((s) => <option key={s}>{s}</option>)}</select></label>
        <label className="text-sm">microbatch <select className="input" value={mb ?? ""} onChange={(e) => setMb(e.target.value === "" ? null : Number(e.target.value))}><option value="">none</option>{mbs.map((m) => <option key={m}>{m}</option>)}</select></label>
        <span className="text-xs text-white/50">{(t1 - t0).toFixed(0)} ms window · device clocks aligned using coordinator offsets</span>
      </div>
      {!tl.lanes.length ? <p className="text-sm text-white/50">Waiting for device telemetry (devices must opt in to share telemetry).</p> : (
        <svg viewBox={`0 0 ${WIDTH} ${height}`} className="w-full" role="img" aria-label="microbatch timeline">
          <defs>
            <marker id="arrowhead" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="#fbbf24" /></marker>
            <marker id="arrowhead-g" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="#34d399" /></marker>
          </defs>
          {tl.lanes.map((l) => (
            <g key={l.device}>
              <text x={4} y={laneY(l.device) + 22} fontSize={11} fill="#cbd5e1">stage {l.stage} · {l.device}</text>
              <line x1={LEFT} x2={WIDTH - 10} y1={laneY(l.device) + 30} y2={laneY(l.device) + 30} stroke="#ffffff12" />
            </g>
          ))}
          {stepSpans.map((s, i) => {
            const selected = mb !== null && s.mb === mb;
            const w = Math.max(x(s.end) - x(s.start), 1);
            return (
              <rect key={i} x={x(s.start)} y={laneY(s.device) + 6} width={w} height={22} rx={2} fill={COLORS[s.kind]} opacity={s.kind === "wait" ? 0.35 : mb === null || selected ? 0.95 : 0.3} stroke={selected ? "#fff" : "none"}>
                <title>{`${s.kind}${s.mb !== undefined ? ` mb${s.mb}` : ""} ${(s.end - s.start).toFixed(2)}ms${s.reason ? ` (${s.reason})` : ""}`}</title>
              </rect>
            );
          })}
          {arrows.map((a) => (
            <line key={a.msgId} x1={x(a.fromT)} y1={laneY(a.fromDevice) + 17} x2={x(a.toT)} y2={laneY(a.toDevice) + 17} stroke={a.type === "activation" ? "#fbbf24" : "#34d399"} strokeWidth={1.5} strokeDasharray={a.type === "gradient" ? "4 3" : undefined} markerEnd={a.type === "activation" ? "url(#arrowhead)" : "url(#arrowhead-g)"}>
              <title>{`${a.type} ${a.bytes} B, ${(a.toT - a.fromT).toFixed(1)} ms on the shared clock`}</title>
            </line>
          ))}
        </svg>
      )}
      <div className="flex flex-wrap gap-3 text-xs text-white/70">
        {Object.entries(COLORS).map(([k, c]) => <span key={k}><span className="mr-1 inline-block h-2 w-3" style={{ background: c }} />{k === "wait" ? "wait (idle)" : k === "fused" ? "fwd+loss+bwd (last stage)" : k}</span>)}
        <span className="text-amber-300">— activation →</span><span className="text-emerald-300">- - gradient ←</span>
      </div>
    </section>
  );
}
