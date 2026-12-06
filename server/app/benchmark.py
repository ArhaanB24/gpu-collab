"""Benchmark aggregation from per-stage step statistics reported by the devices.

Throughput is measured on stage 0's own monotonic clock (one clock, so no cross-device skew).
The limiting stage is the one with the highest measured busy time per step
(compute + readback/send), i.e. the stage that waits least. In data mode every replica runs
the whole model, so the limiting replica is simply the slowest at computing its share, and
the loss comes from replica 0 (every replica computes the same global loss).
"""

from statistics import mean

WARMUP_STEPS = 1


def summarize_run(run: dict) -> dict:
    data = run.get("mode") == "data"
    stages = run["stages"]
    tokens_per_step = run["tokensPerStep"]
    per_stage: dict[int, list[dict]] = {s: [] for s in range(stages)}
    for stat in run["stepStats"]:
        per_stage[stat["stage"]].append(stat)
    steady = {
        s: [x for x in xs if x["step"] >= WARMUP_STEPS] or xs
        for s, xs in per_stage.items()
    }
    if not steady[0]:
        return {**_header(run), "complete": False}
    wall_ms = sum(x["wallMs"] for x in steady[0])
    tokens = tokens_per_step * len(steady[0])
    stage_rows = []
    for s in range(stages):
        xs = steady[s]
        if not xs:
            continue
        busy = mean(x["computeMs"] + (0 if data else x["transferMs"]) for x in xs)
        stage_rows.append(
            {
                "stage": s,
                "deviceId": run["devices"][s],
                "computeMs": mean(x["computeMs"] for x in xs),
                "transferMs": mean(x["transferMs"] for x in xs),
                "waitMs": mean(x["waitMs"] for x in xs),
                "busyMs": busy,
                "bytesSent": mean(x["bytesSent"] for x in xs),
                "bytesRecv": mean(x["bytesRecv"] for x in xs),
            }
        )
    limiting = max(stage_rows, key=lambda r: r["busyMs"]) if stage_rows else None
    loss_stage = 0 if data else stages - 1
    losses = [x["loss"] for x in per_stage[loss_stage] if x.get("loss") is not None]
    return {
        **_header(run),
        "complete": run.get("status") == "complete",
        "tokensPerSec": tokens / (wall_ms / 1000) if wall_ms > 0 else 0,
        "meanStepMs": wall_ms / len(steady[0]),
        "stageStats": stage_rows,
        "limitingStage": limiting["stage"] if limiting else None,
        "totalBytesPerStep": sum(r["bytesSent"] for r in stage_rows),
        "firstLoss": losses[0] if losses else None,
        "lastLoss": losses[-1] if losses else None,
        **(_data_extras(run, steady) if data else {}),
    }


def _data_extras(run: dict, steady: dict[int, list[dict]]) -> dict:
    stats = [x for xs in steady.values() for x in xs]
    return {
        "meanSyncMs": mean(x.get("syncMs", 0.0) for x in stats) if stats else 0.0,
        "resyncs": max((int(x.get("resyncs", 0)) for x in stats), default=0),
        "routes": run.get("routes", ""),
    }


def _header(run: dict) -> dict:
    return {
        "runId": run["runId"],
        "mode": run.get("mode", "pipeline"),
        "exchange": run.get("exchange", ""),
        "participants": run["stages"],
        "status": run.get("status", "running"),
        "tokensPerStep": run["tokensPerStep"],
        "seqLen": run["seqLen"],
        "steps": run["steps"],
        "sweepId": run.get("sweepId"),
    }
