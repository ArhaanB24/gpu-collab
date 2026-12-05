/**
 * NTP-style offset estimate against the coordinator. The sample with the smallest round trip
 * is the least distorted by queueing, so it wins. Offsets are applied by the coordinator to
 * device wall-clock stamps; durations still come from each device's monotonic clock.
 */
export interface ClockSample { offsetMs: number; rttMs: number }

export function bestSample(samples: ClockSample[]): ClockSample | null {
  return samples.length ? samples.reduce((a, b) => (b.rttMs < a.rttMs ? b : a)) : null;
}

/** t0/t1: local wall ms at send/receive; serverMs: coordinator wall ms at reply. */
export function sampleFromPong(t0: number, t1: number, serverMs: number): ClockSample {
  return { offsetMs: serverMs - (t0 + t1) / 2, rttMs: t1 - t0 };
}
