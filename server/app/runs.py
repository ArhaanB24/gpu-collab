"""Run lifecycle for a Room: planning, start/stall watchdogs, completion, failure attribution
and benchmark sweeps. A mixin over Room's state so room.py stays about membership and
messages; behaviour is unchanged from when it lived in room.py."""

import asyncio
import time
import uuid
from typing import Any

from app.benchmark import summarize_run
from app.config import RunCfg
from app.data_mode import data_stall_timeout
from app.planner import ReplicaAssignment, StageAssignment, plan_replicas, plan_stages
from app.state import ActiveRun, Participant

STAGE_READY_TIMEOUT_S = 60.0
STALL_TIMEOUT_S = 60.0
STALL_POLL_S = 2.0


def make_plan(cfg: RunCfg, device_ids: list[str]) -> list:
    if cfg.parallelism == "data":
        return plan_replicas(device_ids, cfg.microbatches)
    return plan_stages(len(cfg.model.layers), device_ids)


def describe(a: StageAssignment | ReplicaAssignment) -> str:
    if isinstance(a, ReplicaAssignment):
        return f"{a.device_id}:replica{a.replica}"
    return f"{a.device_id}:{a.block_start}-{a.block_end}"


class RunsMixin:
    # ---- run lifecycle ------------------------------------------------------------------

    def _spawn(self, coro: Any) -> asyncio.Task:
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _begin_run(
        self, host: Participant, cfg: RunCfg, devices: list | None, sweep_id: str | None
    ) -> bool:
        if self.state in ("starting", "running"):
            host.send_json(
                {
                    "t": "error",
                    "code": "run_active",
                    "message": "a run is already active",
                }
            )
            return False
        ready = [
            p
            for p in self._ordered()
            if p.ready and (devices is None or p.id in devices)
        ]
        try:
            plan = make_plan(cfg, [p.id for p in ready])
        except ValueError as exc:
            host.send_json({"t": "error", "code": "cannot_plan", "message": str(exc)})
            return False
        for p in self.participants.values():
            p.stage = None
        by_id = {p.id: p for p in ready}
        for a in plan:
            by_id[a.device_id].stage = a.stage
        run = ActiveRun(
            run_id=uuid.uuid4().hex[:8], config=cfg, plan=plan, sweep_id=sweep_id
        )
        if not run.is_data:
            run.inflight = {s: set() for s in range(run.stages - 1)}
        run.record = {
            "runId": run.run_id,
            "mode": cfg.parallelism,
            "exchange": cfg.exchange_label,
            "stages": run.stages,
            "devices": [a.device_id for a in plan],
            "tokensPerStep": cfg.tokens_per_step,
            "seqLen": cfg.model.seqLen,
            "steps": cfg.steps,
            "sweepId": sweep_id,
            "stepStats": [],
            "status": "running",
        }
        self.run, self.state, self.last_outcome = run, "starting", None
        self._send_plans(run, by_id)
        self.broadcast_lobby()
        self._spawn(self._watch_start(run))
        self._spawn(self._watch_stall(run))
        return True

    def _send_plans(self, run: ActiveRun, by_id: dict[str, Participant]) -> None:
        wire_plan = [a.to_wire() for a in run.plan]
        self.log_event(
            "plan",
            "info",
            msg=f"{run.config.parallelism} plan for {run.stages} device(s)",
            data={"assignment": ",".join(describe(a) for a in run.plan)},
        )
        base = {"t": "plan", "runId": run.run_id, "config": run.config.model_dump()}
        for a in run.plan:
            if run.is_data:
                msg = {
                    **base,
                    "mode": "data",
                    "replica": a.stage,
                    "replicas": run.stages,
                    "devices": [x.device_id for x in run.plan],
                }
            else:
                msg = {**base, "mode": "pipeline", "plan": wire_plan, "stage": a.stage}
            by_id[a.device_id].send_json(msg)

    async def _watch_start(self, run: ActiveRun) -> None:
        await asyncio.sleep(STAGE_READY_TIMEOUT_S)
        if self.run is run and self.state == "starting":
            missing = min(set(range(run.stages)) - run.stage_ready)
            self.fail_run(
                missing,
                "timeout",
                f"stage {missing} did not finish GPU initialisation within {STAGE_READY_TIMEOUT_S:.0f}s",
            )

    async def _watch_stall(self, run: ActiveRun) -> None:
        # Data mode exchanges a whole gradient per step, so a big model on a slow link is
        # allowed proportionally longer before it counts as a stall.
        timeout = (
            data_stall_timeout(run.config.model.param_count)
            if run.is_data
            else STALL_TIMEOUT_S
        )
        while self.run is run and self.state in ("starting", "running"):
            await asyncio.sleep(STALL_POLL_S)
            if (
                self.state == "running"
                and time.monotonic() - run.last_progress > timeout
            ):
                self._fail_stalled(run, timeout)

    def _fail_stalled(self, run: ActiveRun, timeout: float) -> None:
        if run.is_data and "direct" in run.routes.values():
            # Direct traffic is invisible here and every replica waits on the others, so
            # "silent longest" would name a device at random.
            self._end_run(
                "failed",
                f"no training progress for {timeout:.0f}s; replicas are waiting on each "
                "other over direct links, so the stalled device cannot be identified",
                None,
                "timeout",
            )
            return
        # Heuristic: the device that has been silent longest is the likeliest culprit.
        blamed = min(range(run.stages), key=lambda s: run.last_sent.get(s, 0.0))
        self.fail_run(
            blamed,
            "timeout",
            f"no training progress for {timeout:.0f}s; device {blamed} has been silent longest",
        )

    def _record_benchmark(self, run: ActiveRun, status: str) -> None:
        run.record["status"] = status
        if run.record["stepStats"]:
            self.benchmarks.append(summarize_run(run.record))

    def _complete_run(self, run: ActiveRun) -> None:
        self._record_benchmark(run, "complete")
        self.state = "complete"
        self.last_outcome = {"status": "complete", "runId": run.run_id}
        self.log_event("run_end", "info", msg="run complete")
        self.broadcast(
            {
                "t": "run_complete",
                "runId": run.run_id,
                "benchmark": self.benchmarks[-1] if self.benchmarks else None,
            }
        )
        self.broadcast_lobby()

    def fail_run(self, stage: int, code: str, message: str) -> None:
        self._end_run("failed", message, stage, code)

    def _end_run(self, status: str, message: str, stage: int | None, code: str) -> None:
        run = self.run
        if not run or self.state not in ("starting", "running"):
            return
        self._record_benchmark(run, status)
        self.state = status
        device = (
            run.plan[stage].device_id
            if stage is not None and stage < run.stages
            else None
        )
        self.last_outcome = {
            "status": status,
            "runId": run.run_id,
            "stage": stage,
            "deviceId": device,
            "code": code,
            "message": message,
        }
        self.log_event(
            "error" if status == "failed" else "stop",
            "error" if status == "failed" else "warn",
            stage=stage,
            msg=message,
            data={"code": code, "failedDevice": device},
        )
        self.broadcast(
            {
                "t": "run_failed" if status == "failed" else "run_stopped",
                **self.last_outcome,
            }
        )
        for p in self.participants.values():
            p.stage = None
            p.drained.set()  # a relay blocked on a slow reader must not outlive the run
        self.broadcast_lobby()

    async def _run_sweep(
        self, host: Participant, cfg: RunCfg, ready: list[str]
    ) -> None:
        sweep_id = uuid.uuid4().hex[:6]
        self._sweep_task = asyncio.current_task()
        self.log_event(
            "info", "info", msg=f"benchmark sweep {sweep_id}: 1..{len(ready)} devices"
        )
        for n in range(1, len(ready) + 1):
            live = [d for d in ready if d in self.participants]
            if len(live) < n or not self._begin_run(host, cfg, live[:n], sweep_id):
                break
            run = self.run
            while self.run is run and self.state in ("starting", "running"):
                await asyncio.sleep(0.2)
            if self.state != "complete":
                break
        self._sweep_task = None
        self.log_event("info", "info", msg=f"benchmark sweep {sweep_id} finished")
