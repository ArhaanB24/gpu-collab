/**
 * The GPU worker's message handlers await (engine creation, the fit probe). Run concurrently,
 * a quick restart's prepare disposes the engine the previous probe is still using.
 */
import { describe, expect, it } from "vitest";
import { serialQueue } from "@/lib/train/serialQueue";

describe("serialQueue", () => {
  it("starts a task only after the previous one has finished", async () => {
    const enqueue = serialQueue((e) => { throw e; });
    const order: string[] = [];
    let release!: () => void;
    const first = new Promise<void>((r) => (release = r));
    enqueue(async () => { order.push("a start"); await first; order.push("a end"); });
    enqueue(async () => { order.push("b"); });
    await new Promise((r) => setTimeout(r, 5));
    expect(order).toEqual(["a start"]);
    release();
    await new Promise((r) => setTimeout(r, 5));
    expect(order).toEqual(["a start", "a end", "b"]);
  });

  it("a failing task is reported and does not block the next one", async () => {
    const errors: unknown[] = [];
    const enqueue = serialQueue((e) => errors.push(e));
    let ran = false;
    enqueue(async () => { throw new Error("boom"); });
    enqueue(async () => { ran = true; });
    await new Promise((r) => setTimeout(r, 5));
    expect(ran).toBe(true);
    expect((errors[0] as Error).message).toBe("boom");
  });
});
