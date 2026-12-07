/** UTF-8 byte BPE. IDs 0..255 are bytes; merge i creates ID 256+i.
 * Independent 1024-byte blocks bound encoding work and define reproducible boundaries.
 */
export interface ByteBpe {
  type: "bpe";
  merges: [number, number][];
}

const BLOCK = 1024;
const BASE = 512;
const pair = (a: number, b: number) => a * BASE + b;

function merge(ids: number[], key: number, replacement: number) {
  let out = 0;
  for (let i = 0; i < ids.length; i++) {
    if (i + 1 < ids.length && pair(ids[i], ids[i + 1]) === key) {
      ids[out++] = replacement;
      i++;
    } else ids[out++] = ids[i];
  }
  ids.length = out;
}

function fit(bytes: Uint8Array, target: number): ByteBpe {
  const blocks: number[][] = [];
  for (let i = 0; i < Math.min(bytes.length, 65536); i += BLOCK) {
    blocks.push(Array.from(bytes.subarray(i, i + BLOCK)));
  }
  const merges: [number, number][] = [];
  while (256 + merges.length < target) {
    const counts = new Map<number, number>();
    for (const ids of blocks) {
      for (let i = 1; i < ids.length; i++) {
        const key = pair(ids[i - 1], ids[i]);
        counts.set(key, (counts.get(key) ?? 0) + 1);
      }
    }
    let best = -1, highest = 1;
    for (const [key, count] of counts) {
      if (count > highest || (count === highest && key < best)) {
        best = key;
        highest = count;
      }
    }
    if (best < 0) break;
    for (const ids of blocks) merge(ids, best, 256 + merges.length);
    merges.push([Math.floor(best / BASE), best % BASE]);
  }
  return { type: "bpe", merges };
}

export function encodeBytes(bytes: Uint8Array, tokenizer: ByteBpe): string {
  const ranks = new Map(tokenizer.merges.map(([a, b], i) => [pair(a, b), i]));
  const chunks: string[] = [];
  for (let offset = 0; offset < bytes.length; offset += BLOCK) {
    const ids = Array.from(bytes.subarray(offset, offset + BLOCK));
    while (ids.length > 1) {
      let first = Infinity;
      for (let i = 1; i < ids.length; i++) {
        first = Math.min(first, ranks.get(pair(ids[i - 1], ids[i])) ?? Infinity);
      }
      if (!Number.isFinite(first)) break;
      const [a, b] = tokenizer.merges[first];
      merge(ids, pair(a, b), 256 + first);
    }
    chunks.push(String.fromCharCode(...ids));
  }
  return chunks.join("");
}

let previous: { source: string; target: number; tokenizer: ByteBpe; encoded: string } | undefined;

export function prepareBpe(source: string, target: number) {
  if (previous?.source === source && previous.target === target) return previous;
  const bytes = new TextEncoder().encode(source);
  const tokenizer = fit(bytes, target);
  previous = { source, target, tokenizer, encoded: encodeBytes(bytes, tokenizer) };
  return previous;
}
