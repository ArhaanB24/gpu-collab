/** Data-parallel exchange frames: what a receiver (and the coordinator's twin validator) accepts. */
import { describe, expect, it } from "vitest";
import { roundToBf16 } from "@/lib/train/data/bf16";
import { ExchangeHeader, decodeFrame, encodeExchange, isExchangeHeader, makeExchangeMsgId, validateExchangeHeader } from "@/lib/protocol/frames";

const ctx = { runId: "r1", replicas: 3, paramCount: 1000, tensorCount: 10, maxChunkValues: 400 };

const header = (over: Partial<ExchangeHeader> = {}): ExchangeHeader => {
  const h: ExchangeHeader = {
    runId: "r1", step: 2, type: "param_grad", msgId: "", dtype: "f32",
    srcStage: 1, dstStage: -1, relayTo: [0, 2],
    chunk: 1, chunks: 3, offset: 400, totalValues: 1000, msPerMb: 12.5, lossSum: 40,
    ...over,
  };
  return { ...h, msgId: over.msgId ?? makeExchangeMsgId(h.runId, h.step, h.type, h.srcStage, h.chunk) };
};

describe("exchange frames", () => {
  it("round-trip through the binary envelope", () => {
    const h = header();
    const { header: back, payload } = decodeFrame(encodeExchange(h, new Float32Array(400).fill(2)));
    expect(isExchangeHeader(back)).toBe(true);
    expect(back).toEqual(h);
    expect(payload.length).toBe(400);
  });

  it("accept a valid relayed param_grad chunk", () => {
    expect(validateExchangeHeader(header(), 400, ctx)).toBeNull();
  });

  it("accept a direct frame to one replica", () => {
    expect(validateExchangeHeader(header({ dstStage: 2, relayTo: undefined }), 400, ctx)).toBeNull();
  });

  it.each([
    { name: "totalValues not the parameter count", h: header({ totalValues: 999 }), len: 400, error: "totalValues" },
    { name: "payload past the end", h: header({ offset: 800 }), len: 400, error: "past the end" },
    { name: "chunk larger than allowed", h: header(), len: 401, error: "chunk" },
    { name: "relayTo containing the sender", h: header({ relayTo: [1, 2] }), len: 400, error: "relayTo" },
    { name: "relayTo with duplicates", h: header({ relayTo: [0, 0] }), len: 400, error: "relayTo" },
    { name: "direct frame to itself", h: header({ dstStage: 1, relayTo: undefined }), len: 400, error: "destination" },
    { name: "replica out of range", h: header({ srcStage: 3 }), len: 400, error: "replica" },
    { name: "unknown type", h: header({ type: "activation" as never }), len: 400, error: "type" },
    { name: "msgId mismatch", h: header({ msgId: "r1:2:p:1:9" }), len: 400, error: "msgId" },
    { name: "wrong run", h: header({ runId: "other" }), len: 400, error: "run" },
    { name: "chunk index past chunks", h: header({ chunk: 3 }), len: 400, error: "chunk" },
    { name: "checksum vector of the wrong length", h: header({ checksum: [1, 2] }), len: 400, error: "checksum" },
  ])("reject $name", ({ h, len, error }) => {
    expect(validateExchangeHeader(h, len, ctx)).toContain(error);
  });

  it("size weights_sync as 3 × parameters and checksum frames as one value per tensor", () => {
    expect(validateExchangeHeader(header({ type: "weights_sync", totalValues: 3000, chunks: 8 }), 400, ctx)).toBeNull();
    expect(validateExchangeHeader(header({ type: "checksum", totalValues: 10, chunk: 0, chunks: 1, offset: 0 }), 10, ctx)).toBeNull();
  });

  it("carry bf16 gradients in half the bytes and decode them to the rounded float32 values", () => {
    const values = Float32Array.from({ length: 401 }, (_, i) => Math.sin(i) * 1e-3);
    const f32 = encodeExchange(header(), values);
    const bf16 = encodeExchange(header({ dtype: "bf16" }), values);
    expect(f32.byteLength - bf16.byteLength).toBeGreaterThanOrEqual(401 * 2);
    const rounded = Float32Array.from(values);
    roundToBf16(rounded);
    expect(decodeFrame(bf16).payload).toEqual(rounded);
  });

  it("accept bf16 only on gradient frames of a bf16 run", () => {
    const bf = { ...ctx, gradientDtype: "bf16" as const };
    expect(validateExchangeHeader(header({ dtype: "bf16" }), 400, bf)).toBeNull();
    expect(validateExchangeHeader(header({ dtype: "bf16" }), 400, ctx)).toContain("dtype");
    expect(validateExchangeHeader(header(), 400, bf)).toContain("dtype");
    expect(validateExchangeHeader(header({ type: "weights_sync", totalValues: 3000, chunks: 8, dtype: "bf16" }), 400, bf)).toContain("dtype");
  });
});

