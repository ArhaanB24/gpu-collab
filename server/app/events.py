"""Event sanitising and the coordinator's own log. Server-side twin of
web/src/lib/logging/events.ts: devices sanitise before upload, and the coordinator
sanitises again because it must not trust a client to have done so."""

import re
import time
from collections import deque
from typing import Any

MAX_EVENTS = 50_000
MAX_BATCH = 500

_TOP_KEYS = {
    "seq",
    "t",
    "tWall",
    "source",
    "device",
    "kind",
    "sev",
    "stage",
    "run",
    "step",
    "mb",
    "msg",
    "durMs",
    "bytes",
    "shape",
    "queue",
    "data",
    "tShared",
}
_FORBIDDEN = re.compile(
    r"secret|token|password|passphrase|weights?|tensor|payload|text|sample|^data$",
    re.IGNORECASE,
)
_SEVERITIES = {"debug", "info", "warn", "error"}


def sanitize_event(raw: Any) -> dict | None:
    """Returns a cleaned copy, or None when the event is unusable."""
    if (
        not isinstance(raw, dict)
        or raw.get("sev") not in _SEVERITIES
        or not isinstance(raw.get("kind"), str)
    ):
        return None
    out = {k: v for k, v in raw.items() if k in _TOP_KEYS}
    for key in ("msg", "run", "device", "kind"):
        if isinstance(out.get(key), str):
            out[key] = out[key][:300]
    if isinstance(out.get("shape"), list):
        out["shape"] = [n for n in out["shape"] if isinstance(n, int)][:8]
    data = out.get("data")
    if isinstance(data, dict):
        out["data"] = {
            k: (v[:200] if isinstance(v, str) else v)
            for k, v in data.items()
            if not _FORBIDDEN.search(k)
            and (v is None or isinstance(v, (str, int, float, bool)))
        }
    else:
        out.pop("data", None)
    return out


class EventLog:
    """Bounded combined log. Oldest events are dropped first (bounded memory, never blocks)."""

    def __init__(self) -> None:
        self._events: deque[dict] = deque(maxlen=MAX_EVENTS)
        self._seq = 0

    def coordinator_event(self, kind: str, sev: str = "info", **fields: Any) -> dict:
        now_ms = time.time() * 1000
        self._seq += 1
        data = fields.pop("data", None)
        event = {
            "seq": self._seq,
            "t": time.monotonic() * 1000,
            "tWall": now_ms,
            "tShared": now_ms,
            "source": "coordinator",
            "device": "coordinator",
            "kind": kind,
            "sev": sev,
            **fields,
        }
        if data:
            event["data"] = data
        self._events.append(event)
        return event

    def add_device_events(
        self, device_id: str, events: list, offset_ms: float
    ) -> list[dict]:
        accepted = []
        for raw in events[:MAX_BATCH]:
            event = sanitize_event(raw)
            if event is None or not isinstance(event.get("tWall"), (int, float)):
                continue
            event["source"] = "device"
            event["device"] = device_id
            event["tShared"] = event["tWall"] + offset_ms
            self._events.append(event)
            accepted.append(event)
        return accepted

    def tail(self, n: int) -> list[dict]:
        return list(self._events)[-n:]

    def all(self) -> list[dict]:
        return list(self._events)
