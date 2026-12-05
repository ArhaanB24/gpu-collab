/** Pure routing decisions for data-mode frames on the main thread. */
import { describe, expect, it } from "vitest";
import { acceptDirectFrame, iceServersFromEnv, routeTable } from "@/lib/room/frameRouter";
import { ExchangeHeader, encodeExchange, encodeFrame, makeExchangeMsgId } from "@/lib/protocol/frames";

const header = (over: Partial<ExchangeHeader> = {}): ExchangeHeader => ({
  runId: "r", step: 0, type: "param_grad", msgId: makeExchangeMsgId("r", 0, "param_grad", 1, 0), dtype: "f32",
  srcStage: 1, dstStage: 0, chunk: 0, chunks: 1, offset: 0, totalValues: 4, ...over,
});

describe("iceServersFromEnv", () => {
  it("parses a comma-separated list", () => {
    expect(iceServersFromEnv(" stun:a.example:3478, stun:b.example ")).toEqual([{ urls: "stun:a.example:3478" }, { urls: "stun:b.example" }]);
  });

  it("returns no servers for an empty or missing value", () => {
    expect(iceServersFromEnv("")).toEqual([]);
    expect(iceServersFromEnv(undefined)).toEqual([]);
  });
});

describe("routeTable", () => {
  it("picks the pairs this replica is part of", () => {
    expect(routeTable([[0, 1, "direct"], [0, 2, "relay"], [1, 2, "relay"]], 1)).toEqual({ 0: "direct", 2: "relay" });
  });
});

describe("acceptDirectFrame", () => {
  it("accepts a frame from the channel's peer addressed to me", () => {
    const r = acceptDirectFrame(encodeExchange(header(), new Float32Array(4)), 1, 0);
    expect(r.ok).toBe(true);
  });

  it("rejects a frame claiming another sender", () => {
    const r = acceptDirectFrame(encodeExchange(header({ srcStage: 2 }), new Float32Array(4)), 1, 0);
    expect(!r.ok && r.error).toMatch(/claims replica 2/);
  });

  it("rejects a frame addressed to someone else", () => {
    const r = acceptDirectFrame(encodeExchange(header({ dstStage: 2 }), new Float32Array(4)), 1, 0);
    expect(!r.ok && r.error).toMatch(/addressed/);
  });

  it("rejects pipeline frames and garbage", () => {
    const pipeline = encodeFrame({ runId: "r", step: 0, mb: 0, msgId: "x", type: "activation", srcStage: 1, dstStage: 0, shape: [1], dtype: "f32" }, new Float32Array(1));
    expect(acceptDirectFrame(pipeline, 1, 0).ok).toBe(false);
    expect(acceptDirectFrame(new ArrayBuffer(3), 1, 0).ok).toBe(false);
  });
});
