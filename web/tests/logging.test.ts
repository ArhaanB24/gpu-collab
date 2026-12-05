import "fake-indexeddb/auto";
import { beforeEach, describe, expect, it } from "vitest";
import { DeviceLogger } from "@/lib/logging/deviceLogger";
import { LogEvent, sanitizeEvent, toJsonl } from "@/lib/logging/events";
import { appendEvents, clearEvents, exportJsonl, readEvents } from "@/lib/logging/idb";

const ev = (over: Partial<LogEvent>): LogEvent => ({ seq: 0, t: 1, tWall: 1000, source: "device", device: "d1", kind: "info", sev: "info", ...over });

describe("local log persistence", () => {
  beforeEach(clearEvents);

  it("survives a 'refresh' (fresh DB connection) and filters by step/mb/kind/severity", async () => {
    await appendEvents([
      ev({ seq: 1, kind: "fwd_end", step: 0, mb: 1, stage: 0, run: "r1" }),
      ev({ seq: 2, kind: "bwd_end", step: 0, mb: 2, stage: 1, run: "r1" }),
      ev({ seq: 3, kind: "gpu_error", sev: "error", run: "r2" }),
    ]);
    expect(await readEvents()).toHaveLength(3);
    expect(await readEvents({ mb: 2 })).toHaveLength(1);
    expect(await readEvents({ run: "r1", kind: "fwd_end" })).toHaveLength(1);
    expect(await readEvents({ minSev: "warn" })).toHaveLength(1);
    const lines = (await exportJsonl({ run: "r1" })).trim().split("\n").map((l) => JSON.parse(l));
    expect(lines.map((l) => l.seq)).toEqual([1, 2]);
  });

  it("logger batches outside the hot path", async () => {
    const batches: LogEvent[][] = [];
    const logger = new DeviceLogger("d1", (b) => batches.push(b), { now: () => 5, origin: () => 1000 });
    logger.emit({ kind: "fwd_start", sev: "info", t: 5 });
    logger.emit({ kind: "fwd_end", sev: "info", t: 6 });
    expect(batches).toHaveLength(0);
    logger.flush();
    expect(batches[0].map((e) => e.seq)).toEqual([0, 1]);
    expect(batches[0][0].tWall).toBe(1005);
  });

  it("strips tensors, weights, secrets and free text from events", () => {
    const dirty = ev({ data: { weights: 1, secretKey: "x", roomToken: "y", tensor: "z", sampleText: "hi", ok: 3 } as never, ...({ extra: [1, 2, 3] } as object) });
    const clean = sanitizeEvent(dirty);
    expect(clean.data).toEqual({ ok: 3 });
    expect("extra" in clean).toBe(false);
    expect(toJsonl([clean])).not.toMatch(/secret|weights/i);
  });
});
