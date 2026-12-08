/**
 * Room links keep the secret and host token in the URL *fragment*, which browsers never send
 * to any server, so neither Vercel nor the coordinator's access logs can capture them.
 */
export interface RoomLink { roomId: string; secret: string; hostToken?: string }

export const coordinatorOrigin = () =>
  process.env.NODE_ENV === "development" ? window.location.origin : "https://gpu-collab.onrender.com";

export function buildLink(origin: string, l: RoomLink, asHost: boolean): string {
  const hash = new URLSearchParams({ s: l.secret, ...(asHost && l.hostToken ? { h: l.hostToken } : {}) });
  return `${origin}/room?id=${encodeURIComponent(l.roomId)}#${hash}`;
}

export function parseLink(search: string, hash: string): RoomLink | null {
  const q = new URLSearchParams(search);
  const h = new URLSearchParams(hash.replace(/^#/, ""));
  const roomId = q.get("id"), secret = h.get("s");
  if (!roomId || !/^[0-9a-f]{8}$/.test(roomId) || !secret) return null;
  return { roomId, secret, hostToken: h.get("h") ?? undefined };
}

export const isDevTunnel = (hostname: string) => hostname === process.env.NEXT_PUBLIC_DEV_TUNNEL_HOST;
