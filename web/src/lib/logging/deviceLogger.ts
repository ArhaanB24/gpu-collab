/**
 * Worker/main-side event recorder. Stamps sequence numbers and clocks, sanitises, and hands
 * events out in batches so neither IndexedDB nor the network is touched from the GPU hot path.
 */
import { LogEvent, sanitizeEvent } from "./events";

export type RawEvent = Omit<LogEvent, "seq" | "tWall" | "source" | "device">;

export class DeviceLogger {
  private seq = 0;
  private buffer: LogEvent[] = [];
  private timer: ReturnType<typeof setInterval> | null = null;

  constructor(
    private deviceId: string,
    private flushBatch: (events: LogEvent[]) => void,
    private clock: { now(): number; origin(): number } = { now: () => performance.now(), origin: () => performance.timeOrigin },
  ) {}

  emit = (e: RawEvent): void => {
    const full: LogEvent = { ...e, seq: this.seq++, tWall: this.clock.origin() + e.t, source: "device", device: this.deviceId };
    this.buffer.push(sanitizeEvent(full));
  };

  info(kind: LogEvent["kind"], msg: string, extra: Partial<RawEvent> = {}, sev: LogEvent["sev"] = "info"): void {
    this.emit({ kind, sev, msg, t: this.clock.now(), ...extra });
  }

  startFlushing(everyMs = 250): void {
    this.timer ??= setInterval(() => this.flush(), everyMs);
  }

  flush(): void {
    if (!this.buffer.length) return;
    const batch = this.buffer;
    this.buffer = [];
    this.flushBatch(batch);
  }

  stop(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    this.flush();
  }
}
