/**
 * Host's choice of how devices share the work, plus data mode's exchange options, with the
 * network cost shown before starting: whether data parallelism pays off depends on gradient size
 * vs upload speed, and the host should see that number rather than discover it after a slow run.
 */
import { GradientPrecision, Parallelism, exchangeBytesPerStep } from "@/lib/train/config";
import { TrainingOverrides } from "@/lib/train/runFile";

/** A typical home upload; only used to make the estimate concrete. */
const ASSUMED_UPLOAD_MB_PER_S = 5;
const SYNC_EVERY_CHOICES = [1, 2, 4, 8, 16];

const OPTIONS: Array<{ value: Parallelism; label: string; hint: string }> = [
  { value: "data", label: "Split by data (data parallel)", hint: "every device trains the whole model on part of each step; can speed up training when the model fits on each device and the connection is fast" },
  { value: "pipeline", label: "Split by layers (pipeline)", hint: "each device holds some layers; for models too big for one device" },
];

export interface ModeChoice {
  parallelism: Parallelism;
  gradientPrecision: GradientPrecision;
  syncEvery: number;
}

interface Props {
  value: ModeChoice;
  onChange(v: TrainingOverrides): void;
  paramCount: number | null;
  devices: number;
  disabled: boolean;
}

export function ModePicker({ value, onChange, paramCount, devices, disabled }: Props) {
  return (
    <fieldset className="space-y-1 text-sm" data-testid="mode-picker" disabled={disabled}>
      <legend className="mb-1 text-white/70">How should devices share the work?</legend>
      {OPTIONS.map((o) => (
        <label key={o.value} className="flex items-start gap-2">
          <input type="radio" name="parallelism" value={o.value} checked={value.parallelism === o.value} onChange={() => onChange({ parallelism: o.value, ...(o.value === "pipeline" ? { syncEvery: 1 } : {}) })} />
          <span>{o.label} <span className="text-white/50">— {o.hint}</span></span>
        </label>
      ))}
      {value.parallelism === "data" && <ExchangeOptions value={value} onChange={onChange} paramCount={paramCount} devices={devices} />}
    </fieldset>
  );
}

function ExchangeOptions({ value, onChange, paramCount, devices }: Omit<Props, "disabled">) {
  const perPeerMb = paramCount === null ? null : exchangeBytesPerStep(paramCount, value.gradientPrecision, value.syncEvery) / 2 ** 20;
  const peers = Math.max(1, devices - 1);
  return (
    <div className="ml-6 space-y-1 text-xs text-white/70">
      <label className="flex items-center gap-2">
        <input type="checkbox" checked={value.gradientPrecision === "bf16"} disabled={value.syncEvery > 1} onChange={(e) => onChange({ gradientPrecision: e.currentTarget.checked ? "bf16" : "f32" })} />
        <span>16-bit gradients <span className="text-white/50">— half the data; results differ very slightly from one device{value.syncEvery > 1 ? " (not used when swapping weights)" : ""}</span></span>
      </label>
      <label className="flex items-center gap-2">
        <span>Swap every</span>
        <select className="input py-0 text-xs" value={value.syncEvery} onChange={(e) => onChange({ syncEvery: Number(e.currentTarget.value) })} aria-label="swap every N steps">
          {[...new Set([...SYNC_EVERY_CHOICES, value.syncEvery])].sort((a, b) => a - b).map((k) => <option key={k} value={k}>{k === 1 ? "step (gradients)" : `${k} steps (average weights)`}</option>)}
        </select>
        <span className="text-white/50">{value.syncEvery > 1 ? "less traffic, but each device trains on its own between swaps, which can train worse" : "exact data-parallel training"}</span>
      </label>
      {perPeerMb !== null && (
        <p className="text-white/50" data-testid="network-cost">
          Each device uploads about {(perPeerMb * peers).toFixed(1)} MB per step ({perPeerMb.toFixed(1)} MB to each of {peers} other device{peers === 1 ? "" : "s"}) ≈ {((perPeerMb * peers) / ASSUMED_UPLOAD_MB_PER_S).toFixed(1)} s at {ASSUMED_UPLOAD_MB_PER_S} MB/s upload
          (much less between devices on the same network).
        </p>
      )}
    </div>
  );
}
