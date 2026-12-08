"""Per-room state records: participants and the active run. Separate from room.py so the
lifecycle (runs.py) and relay (relay.py) mixins can share these types without importing Room."""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from app.config import RunCfg
from app.planner import ReplicaAssignment, StageAssignment


class RoomFullError(Exception):
    """A sixth participant tried to join."""


class AuthError(Exception):
    """Wrong room secret."""


@dataclass
class Participant:
    id: str
    name: str
    client_id: str
    is_host: bool
    joined_at: float = field(default_factory=time.time)
    ready: bool = False
    telemetry: bool = False
    caps: dict = field(default_factory=dict)
    offset_ms: float = 0.0
    stage: int | None = None
    outbox: asyncio.Queue = field(default_factory=lambda: asyncio.Queue())
    queued_bytes: int = 0
    closed: bool = False
    # Set whenever bytes leave the outbox; relays waiting on this participant re-check then.
    drained: asyncio.Event = field(default_factory=asyncio.Event)

    def send_json(self, obj: dict) -> None:
        if not self.closed:
            self.outbox.put_nowait(obj)

    def send_bytes(self, data: bytes) -> None:
        if not self.closed:
            self.queued_bytes += len(data)
            self.outbox.put_nowait(data)

    def sent(self, item: Any) -> None:
        """Called by the transport after an outbox item has been written to the socket."""
        if isinstance(item, (bytes, bytearray)):
            self.queued_bytes -= len(item)
            self.drained.set()


@dataclass
class ActiveRun:
    run_id: str
    config: RunCfg
    plan: list[StageAssignment] | list[ReplicaAssignment]
    sweep_id: str | None
    stage_ready: set[int] = field(default_factory=set)
    finished: set[int] = field(default_factory=set)
    inflight: dict[int, set[tuple[int, int]]] = field(default_factory=dict)
    last_sent: dict[int, float] = field(default_factory=dict)
    last_progress: float = field(default_factory=time.monotonic)
    record: dict = field(default_factory=dict)
    # Data mode only: per-replica fit-probe timing and route reports, the settled route
    # table, and final weight checksums (all keyed by replica index).
    probe_ms: dict[int, float] = field(default_factory=dict)
    route_reports: dict[int, dict[int, str]] = field(default_factory=dict)
    routes: dict[tuple[int, int], str] = field(default_factory=dict)
    final_checksums: dict[int, list[float]] = field(default_factory=dict)

    completed_by_stage: dict[int, int] = field(default_factory=dict)

    @property
    def completed_steps(self) -> int:
        if len(self.completed_by_stage) < self.stages:
            return 0
        return min(self.completed_by_stage.values())

    @property
    def stages(self) -> int:
        return len(self.plan)

    @property
    def is_data(self) -> bool:
        return self.config.parallelism == "data"
