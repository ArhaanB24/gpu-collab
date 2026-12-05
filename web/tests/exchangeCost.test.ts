/** The lobby's network estimate must reflect the exchange options, or hosts pick them blind. */
import { describe, expect, it } from "vitest";
import { exchangeBytesPerStep } from "@/lib/train/config";

describe("exchangeBytesPerStep (what one device sends to one other device, averaged per step)", () => {
  const P = 1_000_000;
  it("f32 gradients: 4 bytes per parameter", () => expect(exchangeBytesPerStep(P, "f32", 1)).toBe(4 * P));
  it("bf16 gradients: half that", () => expect(exchangeBytesPerStep(P, "bf16", 1)).toBe(2 * P));
  it("weights every K steps: f32 weights spread over K steps, whatever the gradient precision", () => {
    expect(exchangeBytesPerStep(P, "bf16", 4)).toBe(P);
    expect(exchangeBytesPerStep(P, "f32", 4)).toBe(P);
  });
});
