"""Data-parallel rules the coordinator enforces: which pairs talk directly, when replicas
agree, and how long silence may last. Pure functions, separate from Room so each rule is
testable alone and room.py stays about message plumbing."""

import math

ROUTES = ("direct", "relay")
CHECKSUM_REL_TOLERANCE = 1e-4
# A slow-but-working link must not be mistaken for a stall: allow 0.5 MB/s for the gradient.
BASE_STALL_S = 60.0
MIN_LINK_BYTES_PER_S = 0.5 * 1024 * 1024

Pair = tuple[int, int]


def parse_stage_ready(
    msg: dict, me: int, replicas: int
) -> tuple[float, dict[int, str]]:
    """Validates a data-mode stage_ready; raises ValueError or TypeError with a reason."""
    ms = msg.get("msPerMb")
    if (
        isinstance(ms, bool)
        or not isinstance(ms, (int, float))
        or not math.isfinite(ms)
        or ms <= 0
    ):
        raise ValueError("msPerMb must be a positive number")
    raw = msg.get("routes")
    if not isinstance(raw, dict):
        raise TypeError("routes must map each peer to direct or relay")
    peers = {str(r) for r in range(replicas) if r != me}
    if set(raw) != peers or any(v not in ROUTES for v in raw.values()):
        raise ValueError("routes must name every other replica as direct or relay")
    return float(ms), {int(k): v for k, v in raw.items()}


def reconcile_routes(
    reports: dict[int, dict[int, str]], replicas: int
) -> dict[Pair, str]:
    """A pair is direct only if both ends say so: the two ends can then never disagree."""
    routes = {}
    for a in range(replicas):
        for b in range(a + 1, replicas):
            both = reports[a][b] == "direct" and reports[b][a] == "direct"
            routes[(a, b)] = "direct" if both else "relay"
    return routes


def routes_wire(routes: dict[Pair, str]) -> list[list]:
    return [[a, b, route] for (a, b), route in sorted(routes.items())]


def checksums_agree(a: list[float], b: list[float]) -> bool:
    """Same rule as web/src/lib/train/data/checksum.ts: relative, with an absolute floor near zero."""
    if len(a) != len(b):
        return False
    return all(
        abs(x - y) <= CHECKSUM_REL_TOLERANCE * max(abs(x), abs(y), 1.0)
        for x, y in zip(a, b)
    )


def first_divergent(checksums: dict[int, list[float]], replicas: int) -> int | None:
    """First replica whose final weights differ from replica 0's, or None if all agree."""
    for r in range(1, replicas):
        if not checksums_agree(checksums[0], checksums[r]):
            return r
    return None


def is_checksum(value: object, tensor_count: int) -> bool:
    return (
        isinstance(value, list)
        and len(value) == tensor_count
        and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in value
        )
    )


def data_stall_timeout(param_count: int) -> float:
    return BASE_STALL_S + 4 * param_count / MIN_LINK_BYTES_PER_S
