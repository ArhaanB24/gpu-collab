"""Room message handlers that exist only for data-parallel runs: starting with the settled
route table, per-step progress, direct-link loss, WebRTC signalling and the final weight
check. A mixin over Room's state so room.py stays about the messages both modes share."""

import time

from app.data_mode import reconcile_routes, routes_wire
from app.state import ActiveRun, Participant

RTC_SIGNAL_KINDS = ("offer", "answer", "candidate")
MAX_SIGNAL_CHARS = 65_536


class DataModeMixin:
    def _go(self, run: ActiveRun) -> None:
        self.state = "running"
        run.last_progress = time.monotonic()
        go: dict = {"t": "go", "runId": run.run_id}
        if run.is_data:
            run.routes = reconcile_routes(run.route_reports, run.stages)
            go["routes"] = routes_wire(run.routes)
            go["msPerMb"] = [run.probe_ms[r] for r in range(run.stages)]
            run.record["routes"] = ",".join(f"{a}-{b}:{r}" for a, b, r in go["routes"])
        self.log_event(
            "run_start", "info", msg=f"all {run.stages} devices ready; starting"
        )
        self.broadcast(go)
        self.broadcast_lobby()

    def _on_progress(self, p: Participant, msg: dict) -> None:
        # Direct WebRTC traffic is invisible here, so data-mode replicas report each step.
        run = self.run
        if (
            run
            and run.is_data
            and msg.get("runId") == run.run_id
            and p.stage is not None
        ):
            run.last_progress = run.last_sent[p.stage] = time.monotonic()

    def _on_peer_lost(self, p: Participant, msg: dict) -> None:
        """A direct WebRTC channel closed, or carried an invalid frame. The coordinator cannot
        see that link, so the replica reports it; only pairs the run routed directly count."""
        run, peer = self.run, msg.get("peer")
        if (
            not run
            or not run.is_data
            or msg.get("runId") != run.run_id
            or p.stage is None
        ):
            return
        if not isinstance(peer, int) or isinstance(peer, bool) or peer == p.stage:
            return
        if peer < 0 or peer >= run.stages:
            return
        # With a reason, the peer sent a frame the reporter rejected (over either route): the
        # sender is at fault, which the receiver's own gpu_error would get wrong.
        reason = msg.get("reason")
        if isinstance(reason, str):
            self.fail_run(
                peer,
                "protocol_violation",
                f"replica {peer} sent an invalid frame to replica {p.stage}: {reason[:300]}",
            )
            return
        if run.routes.get((min(p.stage, peer), max(p.stage, peer))) != "direct":
            return
        self.fail_run(
            peer,
            "disconnect",
            f"direct connection between replicas {p.stage} and {peer} closed",
        )

    def _on_rtc_signal(self, p: Participant, msg: dict) -> None:
        """Forwards WebRTC offer/answer/candidate between run members. Never logged: SDP and
        ICE candidates contain IP addresses."""
        run = self.run
        to, kind, payload = msg.get("to"), msg.get("kind"), msg.get("payload")
        target = next(
            (
                x
                for x in self.participants.values()
                if x.stage is not None and x.stage == to
            ),
            None,
        )
        valid = (
            run is not None
            and run.is_data
            and self.state in ("starting", "running")
            and p.stage is not None
            and target is not None
            and target is not p
            and kind in RTC_SIGNAL_KINDS
            and isinstance(payload, str)
            and len(payload) <= MAX_SIGNAL_CHARS
        )
        if not valid:
            p.send_json(
                {"t": "error", "code": "bad_signal", "message": "signal refused"}
            )
            return
        target.send_json(
            {"t": "rtc_signal", "from": p.stage, "kind": kind, "payload": payload}
        )
