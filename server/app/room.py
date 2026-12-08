"""Room state machine: participants, run lifecycle, tensor relay, failure attribution.

Separate from main.py (HTTP/WebSocket transport) so the lifecycle can be tested without
sockets: participants only expose a bounded outbox, and the transport layer drains it.

Lifecycle: lobby -> starting (plan shown, devices initialise) -> running -> complete.
Any disconnect, GPU error, protocol violation, timeout or Stop moves a run to failed/stopped
and names the failing stage. Assignments never change inside a run; a fresh run re-plans.
"""

import asyncio
import hmac
import secrets
import time
import uuid
from typing import Any

from pydantic import ValidationError

from app.config import RunCfg
from app.data_handlers import DataModeMixin
from app.data_mode import (
    first_divergent,
    is_checksum,
    parse_stage_ready,
)
from app.events import MAX_BATCH, EventLog
from app.protocol import MAX_STAGES
from app.relay import RelayMixin
from app.runs import RunsMixin, make_plan
from app.state import ActiveRun, AuthError, Participant, RoomFullError

__all__ = ["AuthError", "Participant", "Room", "RoomFullError", "RoomRegistry"]

ROOM_IDLE_TTL_S = 3600.0


class Room(RunsMixin, RelayMixin, DataModeMixin):
    def __init__(self, room_id: str) -> None:
        self.id = room_id
        self.join_secret = secrets.token_urlsafe(16)
        self.host_token = secrets.token_urlsafe(24)
        self.created_at = time.time()
        self.participants: dict[str, Participant] = {}
        self.state = "lobby"
        self.run: ActiveRun | None = None
        # Host-selected config, validated on upload so the lobby can preview the plan and every
        # participant can see what they are about to train before the host presses Start.
        self.pending: RunCfg | None = None
        self.last_outcome: dict | None = None
        self.log = EventLog()
        self.benchmarks: list[dict] = []
        self._tasks: set[asyncio.Task] = set()
        self._sweep_task: asyncio.Task | None = None

    # ---- membership ---------------------------------------------------------------------

    def check_secret(self, secret: str) -> None:
        if not hmac.compare_digest(secret.encode(), self.join_secret.encode()):
            raise AuthError("wrong room secret")

    def is_host_token(self, token: str | None) -> bool:
        return bool(token) and hmac.compare_digest(
            token.encode(), self.host_token.encode()
        )

    def add_participant(self, name: str, client_id: str, is_host: bool) -> Participant:
        stale = next(
            (p for p in self.participants.values() if p.client_id == client_id), None
        )
        if stale and self.state in ("lobby", "complete", "failed", "stopped"):
            self.remove_participant(stale, "replaced by reconnect")
        if len(self.participants) >= MAX_STAGES:
            self.log_event(
                "room_full",
                "warn",
                msg=f"rejected sixth participant '{name[:40]}': room is limited to {MAX_STAGES} GPU participants",
            )
            raise RoomFullError(
                f"This room already has {MAX_STAGES} GPU participants (the maximum)."
            )
        p = Participant(
            id=uuid.uuid4().hex[:8],
            name=name[:40] or "anon",
            client_id=client_id,
            is_host=is_host,
        )
        # Logged before registering so a joining host gets this event once, from the backlog
        # sent after the handshake, instead of also as a live push.
        self.log_event(
            "info", "info", msg=f"{p.name} joined", device=p.id, data={"host": is_host}
        )
        self.participants[p.id] = p
        self.broadcast_lobby()
        return p

    def remove_participant(self, p: Participant, reason: str) -> None:
        if self.participants.pop(p.id, None) is None:
            return
        p.closed = True
        p.drained.set()  # release any relay waiting for this participant to drain
        self.log_event(
            "disconnect",
            "warn",
            msg=f"{p.name} left: {reason}",
            device=p.id,
            stage=p.stage,
        )
        if self.run and p.stage is not None and self.state in ("starting", "running"):
            self.fail_run(p.stage, "disconnect", f"{p.name} disconnected ({reason})")
        self.broadcast_lobby()

    # ---- logging / broadcast ------------------------------------------------------------

    def log_event(self, kind: str, sev: str = "info", **fields: Any) -> None:
        device = fields.pop("device", "coordinator")
        event = self.log.coordinator_event(kind, sev, **fields)
        event["device"] = device
        if self.run:
            event.setdefault("run", self.run.run_id)
        self._to_hosts({"t": "log", "events": [event]})

    def _to_hosts(self, msg: dict) -> None:
        for p in self.participants.values():
            if p.is_host:
                p.send_json(msg)

    def broadcast(self, msg: dict) -> None:
        for p in self.participants.values():
            p.send_json(msg)

    def snapshot(self) -> dict:
        ready = [p for p in self._ordered() if p.ready]
        preview = []
        config = self._shown_config()
        if ready and config is not None:
            try:
                preview = [
                    a.to_wire() for a in make_plan(config, [p.id for p in ready])
                ]
            except ValueError:
                preview = []
        return {
            "t": "lobby",
            "roomId": self.id,
            "state": self.state,
            "participants": [
                {
                    "id": p.id,
                    "name": p.name,
                    "host": p.is_host,
                    "ready": p.ready,
                    "telemetry": p.telemetry,
                    "stage": p.stage,
                    "caps": p.caps,
                }
                for p in self._ordered()
            ],
            "preview": preview,
            "config": self._config_summary(),
            "run": self._run_summary(),
            "outcome": self.last_outcome,
        }

    def _shown_config(self) -> RunCfg | None:
        return self.pending or (self.run.config if self.run else None)

    def _config_summary(self) -> dict | None:
        """Everything participants may see about the host's model; never the corpus text itself."""
        config = self._shown_config()
        if config is None:
            return None
        return {
            "parallelism": config.parallelism,
            "paramCount": config.model.param_count,
            "model": config.model.model_dump(),
            "steps": config.steps,
            "microbatches": config.microbatches,
            "microbatchSize": config.microbatchSize,
            "corpusChars": len(config.corpus),
            "tokenization": "bpe" if config.tokenizer else "character",
            "corpusSha256": config.corpus_digest,
        }

    def _run_summary(self) -> dict | None:
        if not self.run:
            return None
        return {
            "runId": self.run.run_id,
            "mode": self.run.config.parallelism,
            "plan": [a.to_wire() for a in self.run.plan],
            "steps": self.run.config.steps,
            "completedSteps": self.run.config.steps if self.state == "complete" else self.run.completed_steps,
        }

    def broadcast_lobby(self) -> None:
        self.broadcast(self.snapshot())

    def _ordered(self) -> list[Participant]:
        return sorted(self.participants.values(), key=lambda p: p.joined_at)

    # ---- message handling ---------------------------------------------------------------

    def handle_json(self, p: Participant, msg: dict) -> None:
        kind = msg.get("t")
        handler = getattr(self, f"_on_{kind}", None) if isinstance(kind, str) else None
        if handler is None:
            p.send_json(
                {
                    "t": "error",
                    "code": "unknown_message",
                    "message": f"unknown message type {str(kind)[:40]}",
                }
            )
            return
        handler(p, msg)

    def _host_only(self, p: Participant) -> bool:
        if not p.is_host:
            p.send_json(
                {
                    "t": "error",
                    "code": "not_host",
                    "message": "only the host can do that",
                }
            )
        return p.is_host

    def _on_ping(self, p: Participant, msg: dict) -> None:
        p.send_json({"t": "pong", "t0": msg.get("t0"), "ts": time.time() * 1000})

    def _on_clock(self, p: Participant, msg: dict) -> None:
        offset = msg.get("offsetMs")
        if isinstance(offset, (int, float)) and abs(offset) < 3.6e6:
            p.offset_ms = float(offset)
            self.log_event(
                "clock",
                "debug",
                device=p.id,
                data={
                    "offsetMs": p.offset_ms,
                    "rttMs": msg.get("rttMs")
                    if isinstance(msg.get("rttMs"), (int, float))
                    else None,
                },
            )

    def _on_ready(self, p: Participant, msg: dict) -> None:
        if self.state in ("starting", "running"):
            p.send_json(
                {
                    "t": "error",
                    "code": "run_active",
                    "message": "a run is active; join the next run after it ends",
                }
            )
            return
        caps = msg.get("caps")
        p.caps = (
            {k: v for k, v in caps.items() if isinstance(v, (str, int, float, bool))}
            if isinstance(caps, dict)
            else {}
        )
        p.ready = True
        p.telemetry = bool(msg.get("telemetry"))
        self.log_event(
            "gpu_caps",
            "info",
            device=p.id,
            msg=f"{p.name} opted in to GPU training",
            data={**p.caps, "telemetry": p.telemetry},
        )
        self.broadcast_lobby()

    def _on_unready(self, p: Participant, msg: dict) -> None:
        if p.stage is not None and self.state in ("starting", "running"):
            return
        p.ready = False
        self.broadcast_lobby()

    def _on_telemetry_opt(self, p: Participant, msg: dict) -> None:
        p.telemetry = bool(msg.get("on"))
        self.broadcast_lobby()

    def _on_telemetry(self, p: Participant, msg: dict) -> None:
        events = msg.get("events")
        if not p.telemetry or not isinstance(events, list):
            return
        accepted = self.log.add_device_events(p.id, events[:MAX_BATCH], p.offset_ms)
        if accepted:
            self._to_hosts({"t": "log", "events": accepted})

    def _on_set_config(self, p: Participant, msg: dict) -> None:
        if not self._host_only(p):
            return
        if self.state in ("starting", "running"):
            p.send_json(
                {
                    "t": "error",
                    "code": "run_active",
                    "message": "a run is already active",
                }
            )
            return
        try:
            self.pending = RunCfg.model_validate(msg.get("config"))
        except ValidationError as exc:
            p.send_json(
                {"t": "error", "code": "bad_config", "message": exc.errors()[0]["msg"]}
            )
            return
        self.broadcast_lobby()

    def _on_start(self, p: Participant, msg: dict) -> None:
        if not self._host_only(p):
            return
        try:
            cfg = RunCfg.model_validate(msg.get("config"))
        except ValidationError as exc:
            p.send_json(
                {"t": "error", "code": "bad_config", "message": exc.errors()[0]["msg"]}
            )
            return
        devices = msg.get("devices")
        self._begin_run(p, cfg, devices if isinstance(devices, list) else None, None)

    def _on_sweep(self, p: Participant, msg: dict) -> None:
        if not self._host_only(p):
            return
        try:
            cfg = RunCfg.model_validate(msg.get("config"))
        except ValidationError as exc:
            p.send_json(
                {"t": "error", "code": "bad_config", "message": exc.errors()[0]["msg"]}
            )
            return
        if self.state in ("starting", "running"):
            p.send_json(
                {
                    "t": "error",
                    "code": "run_active",
                    "message": "a run is already active",
                }
            )
            return
        ready = [x.id for x in self._ordered() if x.ready]
        if not ready:
            p.send_json(
                {"t": "error", "code": "no_ready", "message": "no ready participants"}
            )
            return
        self._spawn(self._run_sweep(p, cfg, ready))

    def _on_stage_ready(self, p: Participant, msg: dict) -> None:
        run = self.run
        if (
            not run
            or msg.get("runId") != run.run_id
            or p.stage is None
            or self.state != "starting"
        ):
            return
        if run.is_data:
            try:
                ms, routes = parse_stage_ready(msg, p.stage, run.stages)
            except (TypeError, ValueError) as exc:
                p.send_json(
                    {"t": "error", "code": "bad_stage_ready", "message": str(exc)}
                )
                return
            run.probe_ms[p.stage], run.route_reports[p.stage] = ms, routes
        run.stage_ready.add(p.stage)
        self.log_event("info", "info", device=p.id, stage=p.stage, msg="stage ready")
        if len(run.stage_ready) == run.stages:
            self._go(run)

    def _on_step_stats(self, p: Participant, msg: dict) -> None:
        run = self.run
        stats = msg.get("stats")
        if (
            not run
            or msg.get("runId") != run.run_id
            or p.stage is None
            or not isinstance(stats, dict)
        ):
            return
        clean = {k: v for k, v in stats.items() if isinstance(v, (int, float))}
        clean["stage"] = p.stage
        if not all(
            k in clean
            for k in (
                "step",
                "computeMs",
                "waitMs",
                "transferMs",
                "wallMs",
                "bytesSent",
                "bytesRecv",
            )
        ):
            return
        step = clean["step"]
        if self.state != "running" or type(step) is not int or not 0 <= step < run.config.steps:
            return
        previous = run.completed_steps
        run.completed_by_stage[p.stage] = max(run.completed_by_stage.get(p.stage, 0), step + 1)
        if run.completed_steps > previous:
            self.broadcast({"t": "progress", "runId": run.run_id, "completedSteps": run.completed_steps})
        run.record["stepStats"].append(clean)
        run.last_progress = time.monotonic()
        self._to_hosts({"t": "step_stats", "runId": run.run_id, "stats": clean})
        if "loss" in clean:
            # Loss is the one metric every participant should see, not only the host.
            self.broadcast(
                {
                    "t": "loss",
                    "runId": run.run_id,
                    "step": clean["step"],
                    "loss": clean["loss"],
                }
            )

    def _on_finished(self, p: Participant, msg: dict) -> None:
        run = self.run
        if not run or msg.get("runId") != run.run_id or p.stage is None:
            return
        if run.is_data:
            checksum = msg.get("checksum")
            if not is_checksum(checksum, run.config.model.tensor_count):
                self.fail_run(
                    p.stage,
                    "protocol_violation",
                    f"{p.name} finished without a valid weight checksum",
                )
                return
            run.final_checksums[p.stage] = checksum
        run.finished.add(p.stage)
        if len(run.finished) < run.stages:
            return
        drifted = (
            first_divergent(run.final_checksums, run.stages) if run.is_data else None
        )
        if drifted is not None:
            self.fail_run(
                drifted,
                "divergence",
                f"replica {drifted} finished with different weights from replica 0",
            )
        else:
            self._complete_run(run)

    def _on_gpu_error(self, p: Participant, msg: dict) -> None:
        text = str(msg.get("message", "unknown GPU error"))[:300]
        self.log_event("gpu_error", "error", device=p.id, stage=p.stage, msg=text)
        if self.run and p.stage is not None and self.state in ("starting", "running"):
            # A model that does not fit is not a broken GPU: the device stays ready for a
            # smaller model. A diverged run is nobody's fault: replicas share weights.
            if msg.get("code") == "does_not_fit":
                self.fail_run(p.stage, "does_not_fit", f"{p.name}: {text}")
            elif msg.get("code") == "diverged":
                self._end_run("failed", text, None, "diverged")
            else:
                self.fail_run(p.stage, "gpu_error", f"{p.name} lost its GPU: {text}")
        else:
            p.ready = False
            self.broadcast_lobby()

    def _on_stop(self, p: Participant, msg: dict) -> None:
        reason = f"stopped by {p.name}"
        self.log_event("stop", "warn", device=p.id, stage=p.stage, msg=reason)
        if self._sweep_task:
            self._sweep_task.cancel()
        if self.run and self.state in ("starting", "running"):
            self._end_run("stopped", reason, p.stage, "stop")

    # ---- housekeeping -------------------------------------------------------------------

    def export_jsonl(self) -> str:
        import json

        return "".join(
            json.dumps(e, separators=(",", ":")) + "\n" for e in self.log.all()
        )

    def cancel_tasks(self) -> None:
        for t in list(self._tasks):
            t.cancel()


class RoomRegistry:
    def __init__(self) -> None:
        self.rooms: dict[str, Room] = {}

    def create(self) -> Room:
        self._evict_idle()
        room = Room(uuid.uuid4().hex[:8])
        self.rooms[room.id] = room
        return room

    def get(self, room_id: str) -> Room | None:
        return self.rooms.get(room_id)

    def _evict_idle(self) -> None:
        now = time.time()
        for rid, room in list(self.rooms.items()):
            if not room.participants and now - room.created_at > ROOM_IDLE_TTL_S:
                room.cancel_tasks()
                del self.rooms[rid]
