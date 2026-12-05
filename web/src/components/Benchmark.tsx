"use client";

/**
 * Solo vs multi-device benchmark view (both modes) built only from measured data reported by the
 * devices. Pipeline: the limiting stage has the highest busy time (compute + readback/send) per
 * step. Data: the limiting replica is the slowest to compute its share; "sync" is the gradient exchange.
 */
import { BenchmarkRun } from "@/lib/room/types";

const mb = (b: number) => `${(b / 1048576).toFixed(2)} MB`;

export function Benchmark({ runs, isHost, onSweep, canSweep }: { runs: BenchmarkRun[]; isHost: boolean; onSweep: () => void; canSweep: boolean }) {
  const modeOf = (r: BenchmarkRun) => r.mode ?? "pipeline";
  const latest = new Map<string, BenchmarkRun>();
  // Different exchange settings are different experiments, so each gets its own row.
  for (const r of runs.filter((r) => r.complete)) latest.set(`${modeOf(r)}:${r.exchange ?? ""}:${r.participants}`, r);
  const rows = [...latest.values()].sort((a, b) => modeOf(a).localeCompare(modeOf(b)) || a.participants - b.participants);
  // With one device both modes run the identical computation, so either is the solo baseline.
  const solo = rows.find((r) => r.participants === 1);
  const maxTps = Math.max(1, ...rows.map((r) => r.tokensPerSec ?? 0));

  return (
    <section className="panel space-y-3" data-testid="benchmark">
      <div className="flex items-center gap-3">
        <h2 className="font-medium">Benchmark</h2>
        {isHost && <button className="btn-ghost" onClick={onSweep} disabled={!canSweep}>Run sweep (1…N devices)</button>}
        <span className="text-xs text-white/50">Model, sequence length and tokens per optimizer update are held constant.</span>
      </div>
      {!rows.length ? <p className="text-sm text-white/50">No completed runs yet. Run a sweep or start runs with different participant counts.</p> : (
        <>
          <table className="w-full text-sm">
            <thead className="text-left text-white/50"><tr><th>Mode</th><th>Exchange</th><th>Devices</th><th>Tokens/s</th><th>vs solo</th><th>Step ms</th><th>Bytes/step</th><th>Limiting</th><th>Sync ms</th><th>Routes</th><th>Resyncs</th><th>Loss</th></tr></thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.runId} className="border-t border-white/10">
                  <td>{modeOf(r)}</td>
                  <td className="text-xs">{r.exchange || "—"}</td>
                  <td>{r.participants === 1 ? "1 (solo)" : r.participants}</td>
                  <td className="w-64"><div className="flex items-center gap-2"><div className="h-3 rounded bg-indigo-500" style={{ width: `${((r.tokensPerSec ?? 0) / maxTps) * 100}%`, minWidth: 2 }} />{(r.tokensPerSec ?? 0).toFixed(0)}</div></td>
                  <td>{solo && r.tokensPerSec ? `${(r.tokensPerSec / (solo.tokensPerSec ?? 1)).toFixed(2)}×` : "—"}</td>
                  <td>{r.meanStepMs?.toFixed(0)}</td>
                  <td>{mb(r.totalBytesPerStep ?? 0)}</td>
                  <td>{r.limitingStage ?? "—"}</td>
                  <td>{r.meanSyncMs !== undefined ? r.meanSyncMs.toFixed(0) : "—"}</td>
                  <td className="mono text-xs">{r.routes || "—"}</td>
                  <td>{r.resyncs ?? "—"}</td>
                  <td>{r.firstLoss?.toFixed(2)} → {r.lastLoss?.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {rows.filter((r) => r.stageStats?.length).map((r) => (
            <div key={r.runId} className="text-xs">
              <p className="mb-1 text-white/60">{modeOf(r)}, {r.participants} device(s): per-step mean compute / transfer / wait per {modeOf(r) === "data" ? "replica" : "stage"}</p>
              {r.stageStats!.map((s) => {
                const total = s.computeMs + s.transferMs + s.waitMs || 1;
                return (
                  <div key={s.stage} className="mb-1 flex items-center gap-2">
                    <span className={`w-28 ${s.stage === r.limitingStage ? "font-semibold text-amber-300" : ""}`}>{modeOf(r) === "data" ? "replica" : "stage"} {s.stage}{s.stage === r.limitingStage ? " ◀ limiting" : ""}</span>
                    <div className="flex h-3 w-80 overflow-hidden rounded">
                      <div title={`compute ${s.computeMs.toFixed(1)} ms`} style={{ width: `${(s.computeMs / total) * 100}%` }} className="bg-indigo-500" />
                      <div title={`transfer ${s.transferMs.toFixed(1)} ms`} style={{ width: `${(s.transferMs / total) * 100}%` }} className="bg-amber-400" />
                      <div title={`wait ${s.waitMs.toFixed(1)} ms`} style={{ width: `${(s.waitMs / total) * 100}%` }} className="bg-slate-600" />
                    </div>
                    <span className="text-white/60">{s.computeMs.toFixed(0)} / {s.transferMs.toFixed(0)} / {s.waitMs.toFixed(0)} ms · sent {mb(s.bytesSent)}</span>
                  </div>
                );
              })}
            </div>
          ))}
          <p className="text-xs text-white/50">indigo = compute · amber = readback + send · grey = waiting. Limiting stage = highest compute + transfer time per step, i.e. the stage that waits least.</p>
        </>
      )}
    </section>
  );
}
