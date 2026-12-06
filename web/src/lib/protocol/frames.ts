/**
 * Binary tensor frame: [u32 magic][u32 headerLen][JSON header][pad to 4][payload]. The payload is
 * f32, or bf16 (top 16 bits) when the header's dtype says so; decoding always yields float32.
 * Control and telemetry stay JSON text frames; only tensors use this format so large
 * payloads never pay base64/JSON cost. The coordinator re-implements the same layout
 * in Python (server/app/protocol.py) and validates every frame before relaying.
 */
import { fromBf16Bits, toBf16Bits } from "../train/data/bf16";

export const FRAME_MAGIC = 0x31544347; // "GCT1" little-endian
export const MAX_TENSOR_BYTES = 8 * 1024 * 1024;

export type TensorType = "activation" | "gradient";

export interface TensorHeader {
  runId: string;
  step: number;
  mb: number;
  msgId: string;
  type: TensorType;
  srcStage: number;
  dstStage: number;
  shape: number[];
  dtype: "f32";
}

export function makeMsgId(runId: string, step: number, mb: number, type: TensorType, src: number): string {
  return `${runId}:${step}:${mb}:${type === "activation" ? "a" : "g"}:${src}`;
}

export function encodeFrame(header: TensorHeader | ExchangeHeader, payload: Float32Array): ArrayBuffer {
  const json = new TextEncoder().encode(JSON.stringify(header));
  const headerEnd = 8 + json.length;
  const padded = (headerEnd + 3) & ~3;
  const body = header.dtype === "bf16" ? toBf16Bits(payload) : payload;
  const buf = new ArrayBuffer(padded + body.byteLength);
  const view = new DataView(buf);
  view.setUint32(0, FRAME_MAGIC, true);
  view.setUint32(4, json.length, true);
  new Uint8Array(buf, 8, json.length).set(json);
  new Uint8Array(buf, padded, body.byteLength).set(new Uint8Array(body.buffer, body.byteOffset, body.byteLength));
  return buf;
}

export function decodeFrame(buf: ArrayBuffer): { header: TensorHeader | ExchangeHeader; payload: Float32Array } {
  if (buf.byteLength < 8) throw new Error("frame too short");
  const view = new DataView(buf);
  if (view.getUint32(0, true) !== FRAME_MAGIC) throw new Error("bad frame magic");
  const hl = view.getUint32(4, true);
  if (8 + hl > buf.byteLength) throw new Error("header length exceeds frame");
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, hl))) as TensorHeader | ExchangeHeader;
  const start = (8 + hl + 3) & ~3;
  const bytes = buf.byteLength - start;
  if (header.dtype === "bf16") {
    if (bytes % 2 !== 0) throw new Error("payload not bf16 aligned");
    return { header, payload: fromBf16Bits(new Uint16Array(buf.slice(start))) };
  }
  if (bytes % 4 !== 0) throw new Error("payload not f32 aligned");
  return { header, payload: new Float32Array(buf.slice(start), 0, bytes / 4) };
}

export interface ValidationContext {
  runId: string;
  stages: number;
  step?: number;
  expectedShape: number[];
}

/** Returns an error string, or null when the header is acceptable. */
export function validateHeader(h: TensorHeader, payloadLen: number, ctx: ValidationContext): string | null {
  if (h.runId !== ctx.runId) return `run id mismatch (${h.runId})`;
  if (h.type !== "activation" && h.type !== "gradient") return `bad message type ${h.type}`;
  if (h.dtype !== "f32") return `unsupported dtype ${h.dtype}`;
  if (!Number.isInteger(h.step) || h.step < 0) return "bad step id";
  if (!Number.isInteger(h.mb) || h.mb < 0) return "bad microbatch id";
  for (const s of [h.srcStage, h.dstStage]) if (!Number.isInteger(s) || s < 0 || s >= ctx.stages) return `stage out of range (${s})`;
  const dir = h.type === "activation" ? 1 : -1;
  if (h.dstStage - h.srcStage !== dir) return `${h.type} must travel ${dir > 0 ? "downstream" : "upstream"} by one stage`;
  if (h.shape.length !== ctx.expectedShape.length || h.shape.some((d, i) => d !== ctx.expectedShape[i])) return `unexpected shape [${h.shape}]`;
  const n = h.shape.reduce((a, b) => a * b, 1);
  if (n !== payloadLen) return `payload has ${payloadLen} values, shape implies ${n}`;
  if (n * 4 > MAX_TENSOR_BYTES) return "tensor exceeds size limit";
  if (!Number.isFinite(payloadLen)) return "bad payload";
  return null;
}

// ---- data-parallel exchange ---------------------------------------------------------------

/** param_grad: one replica's gradient; weights_sync: weights + Adam m + v; checksum: final drift check. */
export type ExchangeType = "param_grad" | "weights_sync" | "checksum";
const EXCHANGE_TYPES: ExchangeType[] = ["param_grad", "weights_sync", "checksum"];
const EXCHANGE_CODE: Record<ExchangeType, string> = { param_grad: "p", weights_sync: "w", checksum: "c" };
/** dstStage value meaning "the coordinator fans this frame out to relayTo". */
export const RELAY_FANOUT = -1;

export interface ExchangeHeader {
  runId: string;
  step: number;
  type: ExchangeType;
  msgId: string;
  /** bf16 only on param_grad frames of a run whose gradientPrecision is bf16. */
  dtype: "f32" | "bf16";
  /** Sender's replica index (the wire keeps the pipeline field names). */
  srcStage: number;
  dstStage: number;
  relayTo?: number[];
  chunk: number;
  chunks: number;
  offset: number;
  totalValues: number;
  msPerMb?: number;
  lossSum?: number;
  checksum?: number[];
}

export interface ExchangeContext {
  runId: string;
  replicas: number;
  paramCount: number;
  tensorCount: number;
  maxChunkValues: number;
  /** dtype of this run's param_grad frames; every other frame is f32. Defaults to f32. */
  gradientDtype?: "f32" | "bf16";
}

export function makeExchangeMsgId(runId: string, step: number, type: ExchangeType, src: number, chunk: number): string {
  return `${runId}:${step}:${EXCHANGE_CODE[type]}:${src}:${chunk}`;
}

export const encodeExchange = (h: ExchangeHeader, payload: Float32Array) => encodeFrame(h, payload);

export function isExchangeHeader(h: { type: string }): h is ExchangeHeader {
  return EXCHANGE_TYPES.includes(h.type as ExchangeType);
}

const isIndex = (n: unknown, below: number) => Number.isInteger(n) && (n as number) >= 0 && (n as number) < below;

function expectedValues(type: ExchangeType, ctx: ExchangeContext): number {
  return type === "param_grad" ? ctx.paramCount : type === "weights_sync" ? 3 * ctx.paramCount : ctx.tensorCount;
}

function routeError(h: ExchangeHeader, ctx: ExchangeContext): string | null {
  if (!isIndex(h.srcStage, ctx.replicas)) return `sender replica out of range (${h.srcStage})`;
  if (h.dstStage !== RELAY_FANOUT) {
    if (!isIndex(h.dstStage, ctx.replicas) || h.dstStage === h.srcStage) return `bad destination replica ${h.dstStage}`;
    return h.relayTo === undefined ? null : "relayTo is only allowed on relay fan-out frames";
  }
  const to = h.relayTo;
  if (!Array.isArray(to) || to.length === 0) return "relayTo must list at least one replica";
  if (to.some((r) => !isIndex(r, ctx.replicas) || r === h.srcStage) || new Set(to).size !== to.length) return "relayTo must list distinct other replicas";
  return null;
}

function extrasError(h: ExchangeHeader, ctx: ExchangeContext): string | null {
  for (const key of ["msPerMb", "lossSum"] as const) if (h[key] !== undefined && !Number.isFinite(h[key])) return `bad ${key}`;
  if (h.checksum !== undefined && (!Array.isArray(h.checksum) || h.checksum.length !== ctx.tensorCount || !h.checksum.every(Number.isFinite))) return "bad checksum vector";
  return null;
}

/** Returns an error string, or null when the frame is acceptable. */
export function validateExchangeHeader(h: ExchangeHeader, payloadLen: number, ctx: ExchangeContext): string | null {
  if (h.runId !== ctx.runId) return `run id mismatch (${h.runId})`;
  if (!isExchangeHeader(h)) return `bad message type ${(h as { type: string }).type}`;
  const dtype = h.type === "param_grad" ? (ctx.gradientDtype ?? "f32") : "f32";
  if (h.dtype !== dtype) return `unsupported dtype ${h.dtype} (expected ${dtype})`;
  if (!Number.isInteger(h.step) || h.step < 0) return "bad step id";
  const routing = routeError(h, ctx);
  if (routing) return routing;
  if (h.totalValues !== expectedValues(h.type, ctx)) return `totalValues ${h.totalValues} does not match the model`;
  if (!Number.isInteger(h.chunks) || h.chunks < 1 || !isIndex(h.chunk, h.chunks)) return `bad chunk ${h.chunk}/${h.chunks}`;
  if (payloadLen < 1 || payloadLen > ctx.maxChunkValues) return `chunk of ${payloadLen} values exceeds ${ctx.maxChunkValues}`;
  if (!Number.isInteger(h.offset) || h.offset < 0 || h.offset + payloadLen > h.totalValues) return "payload runs past the end";
  if (h.msgId !== makeExchangeMsgId(h.runId, h.step, h.type, h.srcStage, h.chunk)) return "msgId does not match the header";
  return extrasError(h, ctx);
}
