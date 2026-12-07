/**
 * Room links keep the secret and host token in the URL *fragment*, which browsers never send
 * to any server, so neither Vercel nor the coordinator's access logs can capture them.
 */
export interface RoomLink { roomId: string; apiBase: string; secret: string; hostToken?: string }

export const defaultApiBase = () => process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export function buildLink(origin: string, l: RoomLink, asHost: boolean): string {
  const hash = new URLSearchParams({ s: l.secret, ...(asHost && l.hostToken ? { h: l.hostToken } : {}) });
  return `${origin}/room?id=${encodeURIComponent(l.roomId)}&api=${encodeURIComponent(l.apiBase)}#${hash}`;
}

export function parseLink(search: string, hash: string): RoomLink | null {
  const q = new URLSearchParams(search);
  const h = new URLSearchParams(hash.replace(/^#/, ""));
  const roomId = q.get("id"), secret = h.get("s");
  if (!roomId || !secret) return null;
  return { roomId, secret, apiBase: q.get("api") ?? defaultApiBase(), hostToken: h.get("h") ?? undefined };
}

export const isDevTunnel = (hostname: string) => hostname === process.env.NEXT_PUBLIC_DEV_TUNNEL_HOST;
