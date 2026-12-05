"""Data-parallel exchange frames: the coordinator's twin of web/tests/frames.test.ts. The relay
never forwards a frame it has not fully validated, so these rules are the trust boundary."""

import json
import struct

import pytest

from app.protocol import FRAME_MAGIC, ProtocolError, validate_exchange_frame

CTX = {
    "run_id": "r1",
    "replicas": 3,
    "steps": 5,
    "param_count": 1000,
    "tensor_count": 10,
    "sender_replica": 1,
}


def exchange(n: int = 400, value_bytes: int = 4, **over: object) -> bytes:
    h = {
        "runId": "r1",
        "step": 2,
        "type": "param_grad",
        "dtype": "f32",
        "srcStage": 1,
        "dstStage": -1,
        "relayTo": [0, 2],
        "chunk": 1,
        "chunks": 3,
        "offset": 400,
        "totalValues": 1000,
        "msPerMb": 12.5,
        "lossSum": 40.0,
    }
    h.update(over)
    code = {"param_grad": "p", "weights_sync": "w", "checksum": "c"}.get(
        str(h["type"]), "x"
    )
    h.setdefault(
        "msgId", f"{h['runId']}:{h['step']}:{code}:{h['srcStage']}:{h['chunk']}"
    )
    raw = json.dumps(h).encode()
    pad = (8 + len(raw) + 3) & ~3
    return (
        struct.pack("<II", FRAME_MAGIC, len(raw))
        + raw
        + b"\0" * (pad - 8 - len(raw))
        + b"\0" * (value_bytes * n)
    )


def test_accepts_valid_relay_frame() -> None:
    h = validate_exchange_frame(exchange(), **CTX)
    assert h.relay_to == (0, 2) and h.step == 2 and h.type == "param_grad"


@pytest.mark.parametrize(
    ("over", "n", "message"),
    [
        ({"totalValues": 999}, 400, "totalValues"),
        ({"offset": 800}, 400, "past the end"),
        ({"srcStage": 0, "relayTo": [1, 2]}, 400, "sent by replica 1"),
        ({"relayTo": [1, 2]}, 400, "relayTo"),
        ({"relayTo": [0, 0]}, 400, "relayTo"),
        ({"type": "activation"}, 400, "type"),
        ({"msgId": "r1:2:p:1:9"}, 400, "msgId"),
        ({"runId": "other"}, 400, "run id"),
        ({"chunk": 3}, 400, "chunk"),
        ({"step": 5}, 400, "step"),
        ({"dstStage": 2, "relayTo": None}, 400, "relay"),
        ({}, 1_048_577, "4 MB"),
    ],
)
def test_rejects(over: dict, n: int, message: str) -> None:
    with pytest.raises(ProtocolError, match=message):
        validate_exchange_frame(exchange(n, **over), **CTX)


def test_sizes_for_weights_sync_and_final_checksum() -> None:
    validate_exchange_frame(
        exchange(type="weights_sync", totalValues=3000, chunks=8), **CTX
    )
    # The final checksum round happens after the last step, so step == steps is allowed.
    h = validate_exchange_frame(
        exchange(
            10, type="checksum", totalValues=10, chunk=0, chunks=1, offset=0, step=5
        ),
        **CTX,
    )
    assert h.total_values == 10


def test_bf16_gradients_accepted_at_two_bytes_per_value() -> None:
    h = validate_exchange_frame(
        exchange(401, 2, dtype="bf16"), **CTX, gradient_dtype="bf16"
    )
    assert h.chunk == 1


@pytest.mark.parametrize(
    ("frame", "gradient_dtype"),
    [
        (exchange(400, 2, dtype="bf16"), "f32"),
        (exchange(400), "bf16"),
        (
            exchange(
                400, 2, dtype="bf16", type="weights_sync", totalValues=3000, chunks=8
            ),
            "bf16",
        ),
    ],
)
def test_dtype_must_match_the_run(frame: bytes, gradient_dtype: str) -> None:
    with pytest.raises(ProtocolError, match="dtype"):
        validate_exchange_frame(frame, **CTX, gradient_dtype=gradient_dtype)
