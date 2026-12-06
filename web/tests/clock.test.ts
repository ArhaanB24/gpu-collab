import { describe, expect, it } from "vitest";
import { bestSample, sampleFromPong } from "@/lib/room/clockSync";

describe("clock offset", () => {
  it("recovers a known skew and prefers the lowest-RTT sample", () => {
    const skew = 5000; // device clock is 5s behind the coordinator
    const exact = sampleFromPong(1000, 1020, 1010 + skew);
    const noisy = sampleFromPong(2000, 2200, 2150 + skew);
    expect(exact.offsetMs).toBeCloseTo(skew);
    expect(bestSample([noisy, exact])).toEqual(exact);
  });
});
