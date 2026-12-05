import { describe, expect, it } from "vitest";
import { LayerSpec } from "@/lib/train/config";
import { countParams, describeLayers } from "@/lib/train/modelInfo";

const layers: LayerSpec[] = [
  { type: "attention", heads: 2 }, { type: "mlp", hidden: 32 }, { type: "conv", kernel: 3 },
  { type: "attention", heads: 4 }, { type: "mlp", hidden: 16 }, { type: "conv", kernel: 2 },
];

describe("modelInfo", () => {
  it("counts parameters exactly like the coordinator", () => {
    // Same model and number as PINNED_PARAM_COUNT in server/tests/test_coordinator.py.
    expect(countParams({ vocab: 40, dModel: 16, seqLen: 8, initStd: 0.02, layers })).toBe(5536);
  });

  it("summarises a repeating stack compactly and a mixed one in full", () => {
    const unit: LayerSpec[] = [{ type: "attention", heads: 4 }, { type: "mlp", hidden: 512 }];
    expect(describeLayers([...unit, ...unit, ...unit])).toBe("(attention (4 heads) → mlp (hidden 512)) × 3");
    expect(describeLayers(layers)).toBe(layers.map((l) => describeLayers([l])).join(" → "));
  });
});
