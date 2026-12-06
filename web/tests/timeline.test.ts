import { describe, expect, it } from "vitest";
import { buildTimeline } from "@/lib/logging/timeline";
import { runPipeline, testConfig } from "./helpers/pipeline";

describe("timeline", () => {
  it("links activations forward and gradients back for a selected microbatch", async () => {
    const r = await runPipeline(3, testConfig({ steps: 1 }));
    const tl = buildTimeline(r.events.map((e) => ({ ...e, run: "testrun" })), "testrun");
    expect(tl.lanes.map((l) => l.stage)).toEqual([0, 1, 2]);
    const mb0 = tl.arrows.filter((a) => a.mb === 0);
    expect(mb0.filter((a) => a.type === "activation").map((a) => a.fromDevice + ">" + a.toDevice)).toEqual(["dev0>dev1", "dev1>dev2"]);
    expect(mb0.filter((a) => a.type === "gradient").map((a) => a.fromDevice + ">" + a.toDevice).sort()).toEqual(["dev1>dev0", "dev2>dev1"]);
    expect(tl.spans.some((s) => s.kind === "wait")).toBe(true);
    expect(tl.spans.some((s) => s.kind === "fused" && s.stage === 2)).toBe(true);
  });
});
