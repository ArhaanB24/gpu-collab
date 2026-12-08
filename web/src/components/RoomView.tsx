"use client";

/** Room page: join, GPU opt-in, stage plan, run controls, logs, timeline and benchmark. */
import { useEffect, useMemo, useState, useSyncExternalStore } from "react";
import { RoomClient } from "@/lib/room/roomClient";
import { isReplicaEntry } from "@/lib/room/types";
import { RoomLink, buildLink, parseLink } from "@/lib/room/links";
import { tokensPerStep } from "@/lib/train/config";
import { countParams, describeLayers } from "@/lib/train/modelInfo";
import { MAX_MODEL_FILE_BYTES, parseRunFile, withTrainingOptions } from "@/lib/train/runFile";
import { LogEvent } from "@/lib/logging/events";
import { exportJsonl, readEvents } from "@/lib/logging/idb";
import { Benchmark } from "./Benchmark";
import { LogPanel } from "./LogPanel";
import { Timeline } from "./Timeline";
import { CopyButton } from "./CopyButton";
import { downloadParts, downloadText } from "./download";
import { ModePicker } from "./ModePicker";
import { ModelEditor, readModelDocument } from "./ModelEditor";
import { isDevTunnel } from "@/lib/room/links";
import { ModelHelpDialog } from "./ModelHelpDialog";

const STATE_LABEL: Record<string, string> = { lobby: "Lobby", starting: "Initialising GPUs", running: "Training", complete: "Complete", failed: "Failed", stopped: "Stopped" };
const CONNECTION_LABEL: Record<string, string> = { idle: "not joined", connecting: "connecting…", open: "connected", closed: "disconnected", rejected: "refused" };

function useRoom(link: RoomLink | null, name: string, diagnostics: boolean) {
  const client = useMemo(() => new RoomClient(), []);
  useEffect(() => () => client.close(), [client]);
  const snap = useSyncExternalStore(client.subscribe, client.getSnapshot, client.getSnapshot);
  return { client, snap, join: () => link && client.connect({ ...link, name, diagnostics }) };
}

export function RoomView() {
  const [link, setLink] = useState<RoomLink | null>(null);
  const [ready, setReady] = useState(false);
  const [name, setName] = useState("");
  const [telemetry, setTelemetry] = useState(true);
  const [modelJson, setModelJson] = useState<string | null>(null);
  const [corpus, setCorpus] = useState<string | null>(null);
  const [fileNames, setFileNames] = useState<{ model?: string; corpus?: string }>({});
  const [fileError, setFileError] = useState<string | null>(null);
  const [helpOpen, setHelpOpen] = useState(false);
  const [history, setHistory] = useState<LogEvent[]>([]);
  const [diagnostics, setDiagnostics] = useState(false);
  const { client, snap, join } = useRoom(link, name, diagnostics);
  const draft = useMemo(() => readModelDocument(modelJson), [modelJson]);
  const parsed = useMemo(
    () => (modelJson !== null && corpus !== null ? parseRunFile(modelJson, corpus) : null),
    [modelJson, corpus],
  );
  const config = parsed?.ok ? parsed.config : null;
  const isConnectedHost = snap.connection === "open" && !!snap.me?.host;

  // The coordinator needs the config before Start so every participant can see what they will train.
  useEffect(() => {
    if (config && isConnectedHost) client.setConfig(config);
  }, [client, config, isConnectedHost]);

  useEffect(() => {
    setLink(parseLink(window.location.search, window.location.hash));
    setName(localStorage.getItem("gpucollab.name") ?? `guest-${Math.floor(Math.random() * 900 + 100)}`);
    setReady(true);
    const dev = isDevTunnel(window.location.hostname);
    setDiagnostics(dev);
    if (dev) readEvents({}, 3000).then(setHistory).catch(() => undefined);
  }, []);

  // Whoever holds the host link just created the room; making them click Join as well was a dead step.
  useEffect(() => {
    if (ready && link?.hostToken && snap.connection === "idle") join();
  }, [ready, link, snap.connection, join]);

  if (!ready) return null;
  if (!link) return <p className="p-8">This is not a valid room link. <a className="underline" href="/">Go back</a></p>;

  const me = snap.me;
  const lobby = snap.lobby;
  const isHost = !!me?.host;
  const myInfo = lobby?.participants.find((p) => p.id === me?.id);
  const state = lobby?.state ?? "lobby";
  const active = state === "starting" || state === "running";
  const readyCount = lobby?.participants.filter((p) => p.ready).length ?? 0;
  const plan = (active || state !== "lobby") && lobby?.run ? lobby.run.plan : lobby?.preview ?? [];
  const nameOf = (id: string) => lobby?.participants.find((p) => p.id === id)?.name ?? id;
  const summary = lobby?.config ?? null;
  const runMode = lobby?.run?.mode ?? summary?.parallelism ?? "pipeline";
  const unit = runMode === "data" ? "replica" : "stage";
  const run = lobby?.run;
  const completed = state === "complete" ? run?.steps ?? 0 : run?.completedSteps ?? 0;
  const lastStep = snap.steps.at(-1);
  // Only this device's own step stats reach it, so only its own share can be shown.
  const shareOf = (replica: number) =>
    myInfo?.stage === replica && lastStep?.mbEnd !== undefined ? ` · microbatches ${lastStep.mbStart}–${lastStep.mbEnd - 1} last step` : "";
  const merged = diagnostics ? dedupe([...history, ...snap.localLog]) : [];
  const guestLink = buildLink(window.location.origin, link, false);
  const startBlockers = [
    readyCount < 1 && "enable at least one GPU (\"Enable my GPU\" above)",
    !modelJson?.trim() && "add a model configuration",
    corpus === null && "choose a training text file",
    parsed && !parsed.ok && "fix the model or training text errors",
  ].filter((b): b is string => typeof b === "string");

  const pickFile = async (input: HTMLInputElement, kind: "model" | "corpus") => {
    const file = input.files?.[0];
    // Reset so re-picking the same file after editing it fires onChange again.
    input.value = "";
    if (!file) return;
    if (kind === "model" && file.size > MAX_MODEL_FILE_BYTES) {
      setFileError(`${file.name} is larger than ${MAX_MODEL_FILE_BYTES.toLocaleString()} bytes`);
      return;
    }
    setFileError(null);
    setFileNames((prev) => ({ ...prev, [kind]: file.name }));
    const text = await file.text();
    if (kind === "model") setModelJson(text);
    else setCorpus(text);
  };

  return (
    <main className="mx-auto max-w-6xl space-y-4 p-6">
      {helpOpen && <ModelHelpDialog onClose={() => setHelpOpen(false)} />}
      <header className="flex flex-wrap items-center gap-3">
        <h1 className="text-xl font-semibold">GPU Collab room <span className="mono text-white/50">{link.roomId}</span></h1>
        <span className="rounded bg-white/10 px-2 py-0.5 text-sm" data-testid="room-state">{STATE_LABEL[state]}</span>
        <span className="text-sm text-white/50">{CONNECTION_LABEL[snap.connection] ?? snap.connection}</span>
        {diagnostics && snap.clock && <span className="text-xs text-white/40">clock offset {snap.clock.offsetMs.toFixed(0)} ms (rtt {snap.clock.rttMs.toFixed(0)} ms)</span>}
      </header>

      {snap.connection === "idle" && (
        <form className="panel flex flex-wrap items-center gap-3" onSubmit={(e) => { e.preventDefault(); join(); }}>
          <label className="text-sm text-white/60" htmlFor="display-name">Your name</label>
          <input id="display-name" className="input" value={name} maxLength={40} onChange={(e) => { setName(e.target.value); localStorage.setItem("gpucollab.name", e.target.value); }} aria-label="display name" />
          <button className="btn" type="submit" disabled={!name.trim()}>Join room</button>
        </form>
      )}
      {(snap.connection === "closed" || snap.connection === "rejected") && (
        <section className="panel border-red-500/40 text-red-300" role="alert" data-testid="connection-problem">
          {snap.error ?? (snap.connection === "rejected" ? "The coordinator refused this connection (wrong secret, or the room is full)." : "Connection to the coordinator was lost.")}{" "}
          <button className="btn-ghost ml-2" onClick={join}>Reconnect</button>
        </section>
      )}
      {snap.error && snap.connection === "open" && <p className="text-sm text-amber-300" role="alert">{snap.error}</p>}

      {me && (
        <section className="panel space-y-3" data-testid="gpu-panel">
          <h2 className="font-medium">Your GPU</h2>
          {snap.gpu.status === "off" && (
            <div className="space-y-2">
              <p className="text-sm text-white/70">Nothing runs on your GPU until you opt in. Training uses WebGPU in a background worker.</p>
              {diagnostics && <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={telemetry} onChange={(e) => setTelemetry(e.target.checked)} /> Share device telemetry (timings, sizes, errors) with the host</label>}
              <button className="btn" onClick={() => client.enableGpu(diagnostics && telemetry)} disabled={active}>Enable my GPU and mark ready</button>
            </div>
          )}
          {snap.gpu.status === "starting" && <p className="text-sm">Requesting WebGPU adapter…</p>}
          {snap.gpu.status === "ready" && (
            <div className="flex flex-wrap items-center gap-3 text-sm">
              <span className="text-emerald-300">Ready · {snap.gpu.caps?.description || snap.gpu.caps?.vendor || "WebGPU device"}</span>
              {diagnostics && <label className="flex items-center gap-2"><input type="checkbox" checked={snap.telemetryOptIn} onChange={(e) => client.setTelemetry(e.target.checked)} /> share telemetry with host</label>}
              <button className="btn-ghost" onClick={() => client.disableGpu()} disabled={active}>Release GPU</button>
            </div>
          )}
          {snap.gpu.status === "error" && (
            <div className="flex flex-wrap items-center gap-3">
              <p className="text-red-300" role="alert">GPU error: {snap.gpu.error}</p>
              <button className="btn-ghost" onClick={() => client.retryGpu()} disabled={active}>Try again</button>
            </div>
          )}
          {active && <button className="btn-danger" onClick={() => client.stop()} data-testid="stop-button">Stop run</button>}
        </section>
      )}

      {run && state !== "lobby" && (
        <section className="panel space-y-2" aria-labelledby="training-progress">
          <div className="flex items-baseline justify-between gap-2">
            <h2 id="training-progress" className="font-medium">Training progress</h2>
            <span className="tabular-nums">{Math.floor(100 * completed / run.steps)}%</span>
          </div>
          <progress aria-labelledby="training-progress" value={completed} max={run.steps}
            className="block h-3 w-full overflow-hidden rounded-full [&::-webkit-progress-bar]:bg-slate-700 [&::-webkit-progress-value]:bg-indigo-500 [&::-moz-progress-bar]:bg-indigo-500" />
          <p className="text-sm text-white/70">{completed.toLocaleString()} of {run.steps.toLocaleString()} steps completed
            {state === "starting" && " · Preparing devices"}
            {state === "running" && completed === run.steps && " · Finalizing run"}
            {state === "complete" && " · Training complete"}
            {state === "stopped" && " · Run stopped"}
            {state === "failed" && " · Run failed"}
          </p>
          {run.plan.some(a => a.deviceId === me?.id) && (
            <button className="btn-ghost" onClick={() => downloadText(
              `device-log-${run.runId}-${me?.id}.jsonl`, client.deviceRunLog(run.runId),
            )}>Download this device’s run log</button>
          )}
        </section>
      )}

      {snap.outcome && snap.outcome.status !== "complete" && (
        <section className="panel border-red-500/40" role="alert" data-testid="run-outcome">
          <p className="font-medium text-red-300">Run {snap.outcome.status}{snap.outcome.stage !== undefined && snap.outcome.stage !== null ? ` — failing ${unit} ${snap.outcome.stage} (${nameOf(snap.outcome.deviceId ?? "")})` : ""}</p>
          <p className="text-sm text-white/70">{snap.outcome.message}</p>
          {isHost && <p className="mt-1 text-sm text-white/60">The host can start a fresh run with the remaining ready participants.</p>}
        </section>
      )}

      {snap.weights && (
        <section className="panel" data-testid="weights-download">
          <p className="font-medium">Trained weights ready</p>
          <p className="text-sm text-white/70">
            {runMode === "data"
              ? "This is the full model, identical on every device (checked before the run completed), so one download is enough."
              : "This file holds only the layers your GPU trained. Every participant downloads their own; with more than one device, combine the files with server/scripts/merge_weights.py."}{" "}
            The weights are erased when you close this tab.
          </p>
          <button className="btn mt-2" onClick={() => snap.weights && downloadParts(snap.weights.fileName, snap.weights.parts)}>
            {runMode === "data" ? "Download full model" : "Download"} {snap.weights.fileName}
          </button>
        </section>
      )}

      <div className="grid gap-4 md:grid-cols-2">
        <section className="panel" data-testid="participants">
          <h2 className="mb-2 font-medium">Participants ({lobby?.participants.length ?? 0}/5)</h2>
          <ul className="space-y-1 text-sm">
            {lobby?.participants.map((p) => (
              <li key={p.id} className="flex items-center gap-2">
                <span className={`h-2 w-2 rounded-full ${p.ready ? "bg-emerald-400" : "bg-white/30"}`} />
                {p.name}{p.host && " (host)"}{p.id === me?.id && " (you)"}
                <span className="text-xs text-white/40">{p.ready ? "GPU ready" : "not ready"}{diagnostics && p.telemetry ? " · telemetry" : ""}</span>
                {p.stage !== null && <span className="text-xs text-indigo-300">{unit} {p.stage}</span>}
              </li>
            ))}
          </ul>
          <p className="mt-3 text-xs text-white/60" data-testid="config-summary">
            {summary
              ? summary.model.hiddenWidths ? `Classifier · ${[summary.model.dModel, ...summary.model.hiddenWidths, summary.model.outputActivation === "sigmoid" ? 1 : summary.model.vocab].join(" → ")} · ${countParams(summary.model).toLocaleString()} parameters` : `Model: ${describeLayers(summary.model.layers)} · width ${summary.model.dModel} · seq ${summary.model.seqLen} · ${countParams(summary.model).toLocaleString()} parameters · ${summary.steps} steps · ${summary.corpusChars.toLocaleString()} ${summary.tokenization === "bpe" ? "BPE tokens" : "chars of text"}${diagnostics ? ` (sha256 ${summary.corpusSha256})` : ""}`
              : isHost ? "Set up your model and add training text below." : "Waiting for the host to choose a model."}
          </p>
          {isHost && me && (
            <div className="mt-3 space-y-2 border-t border-white/10 pt-3">
              <div className="flex flex-wrap items-center gap-2 text-sm">
                <label className="btn-ghost cursor-pointer">{fileNames.model ? `model: ${fileNames.model}` : "Choose model.json"}<input className="sr-only" type="file" disabled={active} accept="application/json,.json" aria-label="model.json file" onChange={(e) => pickFile(e.currentTarget, "model")} /></label>
                <label className="btn-ghost cursor-pointer">{fileNames.corpus ? `text: ${fileNames.corpus}` : "Choose TXT or CSV"}<input className="sr-only" type="file" disabled={active} accept="text/plain,text/csv,.txt,.csv" aria-label="training text file" onChange={(e) => pickFile(e.currentTarget, "corpus")} /></label>
                <button className="underline text-white/60" onClick={() => setHelpOpen(true)}>How do I define my model?</button>
              </div>
              <ModelEditor text={modelJson} onChange={setModelJson} disabled={active} />
              {fileError && <p className="text-xs text-red-300" role="alert">{fileError}</p>}
              {parsed && !parsed.ok && (
                <ul className="list-disc pl-5 text-xs text-red-300" role="alert" data-testid="config-errors">{parsed.errors.map((m) => <li key={m}>{m}</li>)}</ul>
              )}
              {!(draft && "hidden" in draft.model) && <ModePicker
                value={{
                  parallelism: draft?.training.parallelism === "data" ? "data" : "pipeline",
                  gradientPrecision: draft?.training.gradientPrecision === "f32" ? "f32" : "bf16",
                  syncEvery: typeof draft?.training.syncEvery === "number" ? draft.training.syncEvery : 1,
                }}
                onChange={(options) => {
                  if (modelJson !== null) setModelJson(withTrainingOptions(modelJson, options));
                }}
                paramCount={config ? countParams(config.model) : null}
                devices={readyCount}
                disabled={active || !draft}
              />}
              {config && <p className="text-xs text-white/50">{tokensPerStep(config)} {config.model.hiddenWidths ? "examples" : "tokens"} per optimizer update · {config.model.hiddenWidths ? config.model.hiddenWidths.length + 1 : config.model.layers.length} layers · {countParams(config.model).toLocaleString()} parameters</p>}
              {!active && startBlockers.length > 0 && <p className="text-xs text-amber-200/80" data-testid="start-blockers">To start: {startBlockers.join(" · ")}</p>}
              <div className="flex flex-wrap gap-2">
                <button className="btn" disabled={active || readyCount < 1 || !config} onClick={() => config && client.startRun(config)} data-testid="start-button">Start training ({readyCount} device{readyCount === 1 ? "" : "s"})</button>
                {diagnostics && <button className="btn-ghost" disabled={active || readyCount < 1 || !config} onClick={() => config && client.startSweep(config)}>Benchmark sweep</button>}
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs text-white/50">
                <span>Invite others (this link has no host rights):</span>
                <input className="input min-w-0 flex-1 text-xs" readOnly value={guestLink} onFocus={(e) => e.currentTarget.select()} aria-label="join link" data-testid="join-link" />
                <CopyButton text={guestLink} label="Copy join link" />
              </div>
            </div>
          )}
        </section>

        <section className="panel" data-testid="stage-plan">
          <h2 className="mb-2 font-medium">Device assignment {state === "lobby" ? "(preview)" : active ? "(fixed for this run)" : "(last run)"}</h2>
          {!plan.length ? <p className="text-sm text-white/50">Waiting for ready devices.</p> : (
            <ol className="space-y-1 text-sm">
              {plan.map((a) => isReplicaEntry(a) ? (
                <li key={`r${a.replica}`} className="flex flex-wrap gap-2">
                  <span className="mono text-indigo-300">replica {a.replica}</span><span>{nameOf(a.deviceId)}</span>
                  <span className="text-white/60">whole model, its share of every step{shareOf(a.replica)}</span>
                </li>
              ) : (
                <li key={a.stage} className="flex flex-wrap gap-2">
                  <span className="mono text-indigo-300">stage {a.stage}</span><span>{nameOf(a.deviceId)}</span>
                  <span className="text-white/60">layers {a.blockStart}–{a.blockEnd - 1}{summary ? `: ${describeLayers(summary.model.layers.slice(a.blockStart, a.blockEnd))}` : ""}{a.hasEmbed ? " + embeddings" : ""}{a.hasHead ? " + head & loss" : ""}</span>
                </li>
              ))}
            </ol>
          )}
          {myInfo?.stage !== null && myInfo?.stage !== undefined && <p className="mt-2 text-sm text-emerald-300">You are {plan.some(isReplicaEntry) ? "replica" : "stage"} {myInfo.stage}.</p>}
        </section>
      </div>

      {snap.losses.length > 0 && <LossChart points={snap.losses.map((s) => ({ x: s.step, y: s.loss }))} />}

      {diagnostics && (
        <>
          <LogPanel title="My device log (persisted on this device)" events={merged} filenamePrefix="device" onExportAll={() => exportJsonl()} />
          {isHost && (
            <>
              <LogPanel title="Combined log (coordinator + opted-in devices)" events={snap.hostLog} filenamePrefix="combined" onExportAll={() => client.downloadCombinedLog()} />
              <Timeline events={snap.hostLog} />
            </>
          )}
          <Benchmark runs={snap.benchmarks} isHost={isHost} canSweep={!active && readyCount > 0 && !!config} onSweep={() => config && client.startSweep(config)} />
          <button className="btn-ghost" onClick={async () => downloadText("device-log.jsonl", await exportJsonl())}>Export my full device log</button>
        </>
      )}
    </main>
  );
}

function dedupe(events: LogEvent[]): LogEvent[] {
  const seen = new Set<string>();
  return events.filter((e) => {
    const k = `${e.device}:${e.source}:${e.seq}:${e.t}`;
    return seen.has(k) ? false : (seen.add(k), true);
  });
}

function LossChart({ points }: { points: { x: number; y: number }[] }) {
  const w = 600, h = 120;
  const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs, Math.min(...xs) + 1), Math.min(...ys), Math.max(...ys)];
  const px = (x: number) => 30 + ((x - x0) / (x1 - x0)) * (w - 40);
  const py = (y: number) => 10 + (1 - (y - y0) / Math.max(y1 - y0, 1e-6)) * (h - 25);
  return (
    <section className="panel" data-testid="loss-chart">
      <h2 className="mb-1 font-medium">Loss (last stage)</h2>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full max-w-2xl" role="img" aria-label="loss curve">
        <polyline fill="none" stroke="#818cf8" strokeWidth={2} points={points.map((p) => `${px(p.x)},${py(p.y)}`).join(" ")} />
        <text x={2} y={14} fontSize={10} fill="#94a3b8">{y1.toFixed(2)}</text><text x={2} y={h - 12} fontSize={10} fill="#94a3b8">{y0.toFixed(2)}</text>
        <text x={30} y={h - 1} fontSize={10} fill="#94a3b8">step {x0}</text><text x={w - 50} y={h - 1} fontSize={10} fill="#94a3b8">step {x1}</text>
      </svg>
    </section>
  );
}
