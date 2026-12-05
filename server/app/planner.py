"""Stage planning (authoritative copy; the web UI mirrors it for lobby previews)."""

from dataclasses import asdict, dataclass

from app.protocol import MAX_STAGES


@dataclass(frozen=True)
class StageAssignment:
    stage: int
    device_id: str
    block_start: int
    block_end: int
    has_embed: bool
    has_head: bool

    def to_wire(self) -> dict:
        d = asdict(self)
        return {
            "stage": d["stage"],
            "deviceId": d["device_id"],
            "blockStart": d["block_start"],
            "blockEnd": d["block_end"],
            "hasEmbed": d["has_embed"],
            "hasHead": d["has_head"],
        }


def plan_stages(n_layers: int, device_ids: list[str]) -> list[StageAssignment]:
    """Splits layers contiguously. The wire format keeps the older block_start/block_end names."""
    stages = len(device_ids)
    if not 1 <= stages <= MAX_STAGES:
        raise ValueError(f"need 1..{MAX_STAGES} devices, got {stages}")
    if n_layers < stages:
        raise ValueError("not enough layers for every stage")
    base, extra = divmod(n_layers, stages)
    cursor = 0
    plan = []
    for stage, device_id in enumerate(device_ids):
        count = base + (1 if stage < extra else 0)
        plan.append(
            StageAssignment(
                stage,
                device_id,
                cursor,
                cursor + count,
                stage == 0,
                stage == stages - 1,
            )
        )
        cursor += count
    return plan


@dataclass(frozen=True)
class ReplicaAssignment:
    """Data mode: every device holds the whole model; the replica index fixes summation order."""

    replica: int
    device_id: str

    @property
    def stage(self) -> int:
        # Failure attribution and benchmark records index runs by "stage"; in data mode it is the replica.
        return self.replica

    def to_wire(self) -> dict:
        return {"replica": self.replica, "deviceId": self.device_id}


def plan_replicas(device_ids: list[str], microbatches: int) -> list[ReplicaAssignment]:
    replicas = len(device_ids)
    if not 1 <= replicas <= MAX_STAGES:
        raise ValueError(f"need 1..{MAX_STAGES} devices, got {replicas}")
    if microbatches < replicas:
        raise ValueError(
            f"data mode needs at least one microbatch per device "
            f"({microbatches} microbatches, {replicas} devices)"
        )
    return [ReplicaAssignment(i, d) for i, d in enumerate(device_ids)]
