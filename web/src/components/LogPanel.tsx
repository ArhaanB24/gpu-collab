"use client";

/**
 * Filterable log table used twice: the device's own persisted log and the host's combined
 * view. Filters mirror the required dimensions (device, stage, run, step, microbatch, event
 * type, severity). Rendering is capped so a long run cannot freeze the page.
 */
import { useMemo, useState } from "react";
import { EventFilter, EventKind, LogEvent, Severity, matchesFilter, toJsonl } from "@/lib/logging/events";
import { downloadText } from "./download";

const SEV_COLOR: Record<Severity, string> = { debug: "text-white/40", info: "text-white/80", warn: "text-amber-300", error: "text-red-400" };
const RENDER_CAP = 400;

interface Props {
  title: string;
  events: LogEvent[];
  filenamePrefix: string;
  /** Optional replacement for "download current view", e.g. server-side full export. */
  extraActions?: React.ReactNode;
  onExportAll?: () => Promise<string>;
}

const num = (v: string) => (v === "" ? undefined : Number(v));

export function LogPanel({ title, events, filenamePrefix, extraActions, onExportAll }: Props) {
  const [f, setF] = useState<EventFilter>({});
  const set = (patch: Partial<EventFilter>) => setF((prev) => ({ ...prev, ...patch }));
  const filtered = useMemo(() => events.filter((e) => matchesFilter(e, f)), [events, f]);
  const devices = useMemo(() => [...new Set(events.map((e) => e.device))], [events]);
  const runs = useMemo(() => [...new Set(events.map((e) => e.run).filter(Boolean))] as string[], [events]);
  const kinds = useMemo(() => [...new Set(events.map((e) => e.kind))].sort() as EventKind[], [events]);
  const shown = filtered.slice(-RENDER_CAP).reverse();

  return (
    <section className="panel space-y-3" data-testid={`log-${filenamePrefix}`}>
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="mr-2 font-medium">{title}</h2>
        <select className="input" value={f.device ?? ""} onChange={(e) => set({ device: e.target.value || undefined })}>
          <option value="">all devices</option>{devices.map((d) => <option key={d}>{d}</option>)}
        </select>
        <select className="input" value={f.run ?? ""} onChange={(e) => set({ run: e.target.value || undefined })}>
          <option value="">all runs</option>{runs.map((d) => <option key={d}>{d}</option>)}
        </select>
        <select className="input" value={f.kind ?? ""} onChange={(e) => set({ kind: (e.target.value || undefined) as EventKind | undefined })}>
          <option value="">all types</option>{kinds.map((d) => <option key={d}>{d}</option>)}
        </select>
        <select className="input" value={f.minSev ?? ""} onChange={(e) => set({ minSev: (e.target.value || undefined) as Severity | undefined })}>
          <option value="">any severity</option><option value="info">info+</option><option value="warn">warn+</option><option value="error">error</option>
        </select>
        {(["stage", "step", "mb"] as const).map((k) => (
          <input key={k} className="input w-20" placeholder={k} inputMode="numeric" onChange={(e) => set({ [k]: num(e.target.value) })} />
        ))}
        <input className="input w-36" placeholder="search" onChange={(e) => set({ text: e.target.value || undefined })} />
        <span className="text-xs text-white/50">{filtered.length} / {events.length}</span>
        <button className="btn-ghost" onClick={() => downloadText(`${filenamePrefix}-view.jsonl`, toJsonl(filtered))}>Download view (JSONL)</button>
        {onExportAll && <button className="btn-ghost" onClick={async () => downloadText(`${filenamePrefix}-all.jsonl`, await onExportAll())}>Download all</button>}
        {extraActions}
      </div>
      <div className="mono max-h-72 overflow-auto text-xs leading-5">
        {shown.map((e) => (
          <div key={`${e.device}:${e.seq}:${e.t}:${e.source}`} className={SEV_COLOR[e.sev]}>
            <span className="text-white/40">{new Date(e.tShared ?? e.tWall).toISOString().slice(11, 23)}</span>{" "}
            <span>{e.device}</span> <span className="text-indigo-300">{e.kind}</span>
            {e.stage !== undefined && <span> s{e.stage}</span>}{e.step !== undefined && <span> step{e.step}</span>}{e.mb !== undefined && <span> mb{e.mb}</span>}
            {e.durMs !== undefined && <span> {e.durMs.toFixed(1)}ms</span>}{e.bytes !== undefined && <span> {e.bytes}B</span>}
            {e.shape && <span> [{e.shape.join("x")}]</span>}{e.queue !== undefined && <span> q={e.queue}</span>}
            {e.msg && <span> — {e.msg}</span>}
          </div>
        ))}
        {!shown.length && <p className="text-white/40">No events.</p>}
      </div>
    </section>
  );
}
