/**
 * Stage planning: contiguous layer ranges, one stage per ready device. Kept as a pure
 * function mirrored by the coordinator (server/app/planner.py) which is authoritative;
 * the UI uses this copy only to preview the plan in the lobby.
 */
import { MAX_STAGES } from "./config";

export interface StageAssignment {
  stage: number;
  deviceId: string;
  /** Layer indices; the wire format keeps the older "block" names. */
  blockStart: number;
  blockEnd: number;
  hasEmbed: boolean;
  hasHead: boolean;
}

/** Remainder layers go to the earliest stages (so 6 layers over 5 stages = 2,1,1,1,1). */
export function planStages(nLayers: number, deviceIds: string[]): StageAssignment[] {
  const s = deviceIds.length;
  if (s < 1 || s > MAX_STAGES) throw new Error(`need 1..${MAX_STAGES} devices, got ${s}`);
  if (nLayers < s) throw new Error("not enough layers for every stage");
  const base = Math.floor(nLayers / s);
  const extra = nLayers % s;
  let cursor = 0;
  return deviceIds.map((deviceId, stage) => {
    const n = base + (stage < extra ? 1 : 0);
    const a: StageAssignment = { stage, deviceId, blockStart: cursor, blockEnd: cursor + n, hasEmbed: stage === 0, hasHead: stage === s - 1 };
    cursor += n;
    return a;
  });
}
