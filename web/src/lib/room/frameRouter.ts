/**
 * Pure routing decisions for data-mode frames on the main thread. Separate from peerLinks.ts
 * (which needs a real RTCPeerConnection) so these rules are unit-tested. Full frame validation
 * happens in the worker's runtime; the main thread checks only what it alone knows: which
 * peer's data channel a frame actually arrived on.
 */
import { decodeFrame, isExchangeHeader } from "../protocol/frames";
import { Route } from "../train/workerProtocol";

export function iceServersFromEnv(raw: string | undefined): RTCIceServer[] {
  return (raw ?? "").split(",").map((s) => s.trim()).filter(Boolean).map((urls) => ({ urls }));
}

/** The coordinator's settled table, reduced to this replica's peers. */
export function routeTable(pairs: Array<[number, number, Route]>, me: number): Record<number, Route> {
  const out: Record<number, Route> = {};
  for (const [a, b, route] of pairs) {
    if (a === me) out[b] = route;
    else if (b === me) out[a] = route;
  }
  return out;
}

export function acceptDirectFrame(buf: ArrayBuffer, from: number, me: number): { ok: true } | { ok: false; error: string } {
  let header;
  try {
    header = decodeFrame(buf).header;
  } catch (e) {
    return { ok: false, error: `undecodable frame: ${(e as Error).message}` };
  }
  if (!isExchangeHeader(header)) return { ok: false, error: `unexpected ${header.type} frame on a data channel` };
  if (header.srcStage !== from) return { ok: false, error: `frame on replica ${from}'s channel claims replica ${header.srcStage}` };
  if (header.dstStage !== me) return { ok: false, error: `frame addressed to replica ${header.dstStage}, not ${me}` };
  return { ok: true };
}
