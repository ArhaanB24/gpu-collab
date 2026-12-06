"""Binary tensor relay for a Room. The coordinator never forwards a frame it has not fully
validated; separate from room.py because it is the hot path and the trust boundary."""

import os
import time

from app.protocol import (
    ExchangeHeader,
    ProtocolError,
    validate_exchange_frame,
    validate_tensor_frame,
)
from app.state import ActiveRun, Participant

MAX_QUEUED_BYTES = 16 * 1024 * 1024
# Data mode outbox bound per participant; coordinator memory per room ≈ participants × this.
DATA_OUTBOX_BYTES = int(os.environ.get("DATA_OUTBOX_BYTES", str(32 * 1024 * 1024)))


class RelayMixin:
    # ---- tensor relay -------------------------------------------------------------------

    async def handle_binary(self, p: Participant, data: bytes) -> None:
        run = self.run
        if not run or self.state != "running" or p.stage is None:
            return
        if run.is_data:
            await self._relay_exchange(run, p, data)
            return
        try:
            header = validate_tensor_frame(
                data,
                run_id=run.run_id,
                stages=run.stages,
                steps=run.config.steps,
                microbatches=run.config.microbatches,
                expected_shape=run.config.tensor_shape,
                sender_stage=p.stage,
            )
            self._track_inflight(run, header.type, header.src, header.step, header.mb)
        except ProtocolError as exc:
            self.fail_run(
                p.stage,
                "protocol_violation",
                f"stage {p.stage} ({p.name}) violated the protocol: {exc}",
            )
            return
        dst = next(
            (x for x in self.participants.values() if x.stage == header.dst), None
        )
        if dst is None:
            self.fail_run(
                header.dst, "disconnect", f"stage {header.dst} is not connected"
            )
            return
        if dst.queued_bytes + len(data) > MAX_QUEUED_BYTES:
            self.fail_run(
                header.dst,
                "backpressure",
                f"stage {header.dst} ({dst.name}) is too slow to drain tensors ({dst.queued_bytes} bytes queued)",
            )
            return
        run.last_sent[header.src] = time.monotonic()
        run.last_progress = time.monotonic()
        dst.send_bytes(data)

    def _track_inflight(
        self, run: ActiveRun, kind: str, src: int, step: int, mb: int
    ) -> None:
        # Edge e connects stage e -> e+1; at most (stages - e) microbatches may be unanswered.
        edge = src if kind == "activation" else src - 1
        pending = run.inflight[edge]
        key = (step, mb)
        if kind == "activation":
            if key in pending:
                raise ProtocolError(
                    f"duplicate activation for step {step} microbatch {mb}"
                )
            pending.add(key)
            if len(pending) > run.stages - edge:
                raise ProtocolError(
                    f"more than {run.stages - edge} microbatches in flight on edge {edge}->{edge + 1}"
                )
        elif key not in pending:
            raise ProtocolError(
                f"gradient for step {step} microbatch {mb} without a matching activation"
            )
        else:
            pending.discard(key)

    # ---- data mode ------------------------------------------------------------------------

    async def _relay_exchange(
        self, run: ActiveRun, p: Participant, data: bytes
    ) -> None:
        try:
            header = validate_exchange_frame(
                data,
                run_id=run.run_id,
                replicas=run.stages,
                steps=run.config.steps,
                param_count=run.config.model.param_count,
                tensor_count=run.config.model.tensor_count,
                sender_replica=p.stage,
                gradient_dtype=run.config.gradient_dtype,
            )
            check_exchange_rules(run, header)
        except ProtocolError as exc:
            self.fail_run(
                p.stage,
                "protocol_violation",
                f"replica {p.stage} ({p.name}) violated the protocol: {exc}",
            )
            return
        run.last_sent[header.src] = run.last_progress = time.monotonic()
        for replica in header.relay_to:
            dst = next(
                (x for x in self.participants.values() if x.stage == replica), None
            )
            if dst is None:
                self.fail_run(
                    replica, "disconnect", f"replica {replica} is not connected"
                )
                return
            if not await self._wait_for_room(run, dst, len(data)):
                return
            dst.send_bytes(data)

    async def _wait_for_room(self, run: ActiveRun, dst: Participant, size: int) -> bool:
        """Backpressure: while dst's outbox is over the bound, stop reading the sender's
        socket (this coroutine is the sender's receive loop), so TCP slows the sender instead
        of the coordinator's memory growing. False if the run ended or dst left meanwhile."""
        while dst.queued_bytes + size > DATA_OUTBOX_BYTES and dst.queued_bytes > 0:
            dst.drained.clear()
            await dst.drained.wait()
            if self.run is not run or self.state != "running" or dst.closed:
                return False
        return True


def check_exchange_rules(run: ActiveRun, header: ExchangeHeader) -> None:
    """Rules that need the run's state, beyond the frame's own validity."""
    if header.type == "weights_sync" and header.src != 0:
        raise ProtocolError("only replica 0 may send weights_sync")
    for replica in header.relay_to:
        pair = (min(header.src, replica), max(header.src, replica))
        if run.routes.get(pair) != "relay":
            raise ProtocolError(
                f"replicas {pair[0]} and {pair[1]} are connected directly; relay refused"
            )
