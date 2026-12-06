/**
 * Streamed, order-independent summation of every replica's gradient. Chunk i is summed only once
 * all R replicas' copies of it have arrived, always in replica order 0..R-1, so every replica gets
 * bit-identical results whatever order the network delivers chunks in. Peer copies are dropped as
 * soon as their chunk is summed. A peer's chunks wait here until this replica's own copy exists, so
 * a peer that finishes compute first can park a whole gradient (bounded by one step).
 */
export interface ChunkBound {
  chunk: number;
  offset: number;
  length: number;
}

export function chunkBounds(totalValues: number, maxChunkValues: number): ChunkBound[] {
  const out: ChunkBound[] = [];
  for (let offset = 0, chunk = 0; offset < totalValues; offset += maxChunkValues, chunk++) {
    out.push({ chunk, offset, length: Math.min(maxChunkValues, totalValues - offset) });
  }
  return out;
}

export class ChunkedSum {
  private readonly bounds: ChunkBound[];
  private pending = new Map<number, Array<Float32Array | undefined>>();
  private completed = 0;

  constructor(totalValues: number, private readonly replicas: number, maxChunkValues: number) {
    this.bounds = chunkBounds(totalValues, maxChunkValues);
  }

  /** Returns the chunks this arrival completed (zero or one). */
  add(replica: number, chunk: number, data: Float32Array): Array<{ offset: number; sum: Float32Array }> {
    const bound = this.bounds[chunk];
    if (!bound || data.length !== bound.length) throw new Error(`chunk ${chunk} has ${data.length} values, expected ${bound?.length ?? "none"}`);
    const parts = this.pending.get(chunk) ?? new Array<Float32Array | undefined>(this.replicas);
    if (parts[replica]) throw new Error(`duplicate chunk ${chunk} from replica ${replica}`);
    parts[replica] = data;
    if (parts.filter(Boolean).length < this.replicas) {
      this.pending.set(chunk, parts);
      return [];
    }
    this.pending.delete(chunk);
    this.completed++;
    const sum = new Float32Array(bound.length);
    for (const part of parts as Float32Array[]) for (let i = 0; i < sum.length; i++) sum[i] += part[i];
    return [{ offset: bound.offset, sum }];
  }

  get pendingChunks(): number {
    return this.pending.size;
  }

  get done(): boolean {
    return this.completed === this.bounds.length;
  }
}
