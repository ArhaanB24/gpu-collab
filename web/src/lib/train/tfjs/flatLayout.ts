/**
 * Maps a global flat offset (the order gradients and state travel on the wire) onto individual
 * tensors, staging partial writes until a tensor is complete. Separate from the engine because
 * it is pure bookkeeping, and because streamed exchange depends on it never holding more than
 * the tensors currently being filled (host RAM must not scale with replica count).
 */
export interface FlatEntry<K> {
  key: K;
  size: number;
  start: number;
}

export function flatEntries<K>(items: Array<{ key: K; size: number }>, base = 0): FlatEntry<K>[] {
  let start = base;
  return items.map(({ key, size }) => {
    const e = { key, size, start };
    start += size;
    return e;
  });
}

/** Collects slices; calls `onComplete` with a tensor's full contents once every value has arrived. */
export class FlatWriter<K> {
  private staging = new Map<FlatEntry<K>, { buf: Float32Array; filled: number }>();

  constructor(private entries: FlatEntry<K>[], private onComplete: (key: K, data: Float32Array) => void) {}

  write(offset: number, data: Float32Array): void {
    const end = offset + data.length;
    for (const e of this.entries) {
      const from = Math.max(offset, e.start), to = Math.min(end, e.start + e.size);
      if (from >= to) continue;
      const slot = this.staging.get(e) ?? { buf: new Float32Array(e.size), filled: 0 };
      slot.buf.set(data.subarray(from - offset, to - offset), from - e.start);
      slot.filled += to - from;
      if (slot.filled < e.size) this.staging.set(e, slot);
      else {
        this.staging.delete(e);
        this.onComplete(e.key, slot.buf);
      }
    }
  }

  get pendingTensors(): number {
    return this.staging.size;
  }
}
