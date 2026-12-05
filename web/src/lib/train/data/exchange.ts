/**
 * Collectors for what replicas exchange: one step's gradients from everyone, a resync of
 * replica 0's state, and final checksum vectors. Separate from the runtime's step loop so the
 * "when is this complete" bookkeeping can be read on its own; every collector settles exactly
 * once (resolved, or rejected when the run stops), so nothing awaiting it can hang.
 */
import { ChunkedSum } from "./chunkedSum";

/**
 * One chunk size for every route and replica: the streamed sum needs identical chunk
 * boundaries everywhere, and 64 KB fits the smallest WebRTC message limit browsers use.
 */
export const EXCHANGE_CHUNK_VALUES = 16_000;

export class StoppedError extends Error {}

interface Deferred<T> {
  promise: Promise<T>;
  resolve(v: T): void;
  reject(e: Error): void;
}

function deferred<T>(): Deferred<T> {
  let resolve!: (v: T) => void, reject!: (e: Error) => void;
  const promise = new Promise<T>((res, rej) => ((resolve = res), (reject = rej)));
  promise.catch(() => undefined); // a stopped run may never await it
  return { promise, resolve, reject };
}

/** Cuts a stream of per-tensor arrays into fixed-size chunks in global flat order. */
export async function* chunked(parts: AsyncIterable<Float32Array>, size = EXCHANGE_CHUNK_VALUES): AsyncGenerator<{ chunk: number; offset: number; data: Float32Array }> {
  let buf = new Float32Array(size), fill = 0, chunk = 0, offset = 0;
  for await (const part of parts) {
    for (let at = 0; at < part.length; ) {
      const n = Math.min(size - fill, part.length - at);
      buf.set(part.subarray(at, at + n), fill);
      fill += n;
      at += n;
      if (fill === size) {
        yield { chunk: chunk++, offset, data: buf };
        offset += size;
        buf = new Float32Array(size);
        fill = 0;
      }
    }
  }
  if (fill > 0) yield { chunk, offset, data: buf.subarray(0, fill) };
}

export const chunkCount = (total: number) => Math.ceil(total / EXCHANGE_CHUNK_VALUES);

export interface ReplicaMeta {
  msPerMb: number;
  lossSum: number;
  checksum?: Float32Array;
}

/** One step's gradients from all replicas; completed chunk sums go straight to `onSlice`. */
export class GradientCollector {
  private sum: ChunkedSum;
  private meta: Array<ReplicaMeta | undefined>;
  private settled = deferred<ReplicaMeta[]>();

  constructor(paramCount: number, private replicas: number, private onSlice: (offset: number, sum: Float32Array) => void) {
    this.sum = new ChunkedSum(paramCount, replicas, EXCHANGE_CHUNK_VALUES);
    this.meta = new Array(replicas);
  }

  get done(): Promise<ReplicaMeta[]> {
    return this.settled.promise;
  }

  add(replica: number, chunk: number, data: Float32Array, meta?: ReplicaMeta): void {
    if (meta) this.meta[replica] = meta;
    for (const { offset, sum } of this.sum.add(replica, chunk, data)) this.onSlice(offset, sum);
    if (this.sum.done && this.meta.filter(Boolean).length === this.replicas) this.settled.resolve(this.meta as ReplicaMeta[]);
  }

  reject(e: Error) {
    this.settled.reject(e);
  }
}

/**
 * Replica 0's weights + Adam state. Chunks may arrive before this replica has finished its own
 * update for the step, so they are held until `activate`, then written straight through.
 */
export class StateCollector {
  private held: Array<{ offset: number; data: Float32Array }> = [];
  private active = false;
  private received = 0;
  private settled = deferred<void>();

  constructor(private total: number, private write: (offset: number, data: Float32Array) => void) {}

  get done(): Promise<void> {
    return this.settled.promise;
  }

  add(offset: number, data: Float32Array): void {
    if (!this.active) {
      this.held.push({ offset, data });
      return;
    }
    this.write(offset, data);
    this.received += data.length;
    if (this.received === this.total) this.settled.resolve();
  }

  activate(): Promise<void> {
    this.active = true;
    const held = this.held;
    this.held = [];
    for (const h of held) this.add(h.offset, h.data);
    return this.done;
  }

  reject(e: Error) {
    this.settled.reject(e);
  }
}

/** One checksum vector per replica, for one final-round attempt. */
export class ChecksumCollector {
  private vectors: Array<Float32Array | undefined>;
  private settled = deferred<Float32Array[]>();

  constructor(private replicas: number) {
    this.vectors = new Array(replicas);
  }

  get done(): Promise<Float32Array[]> {
    return this.settled.promise;
  }

  has(replica: number): boolean {
    return this.vectors[replica] !== undefined;
  }

  add(replica: number, data: Float32Array): void {
    this.vectors[replica] = data;
    if (this.vectors.filter(Boolean).length === this.replicas) this.settled.resolve(this.vectors as Float32Array[]);
  }

  reject(e: Error) {
    this.settled.reject(e);
  }
}
