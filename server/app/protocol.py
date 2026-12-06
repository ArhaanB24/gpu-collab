"""Wire protocol validation. Separate from room logic because every relayed byte crosses this
boundary: the coordinator never forwards a frame it has not fully validated.

Binary tensor frame: [u32 magic][u32 header_len][JSON header][pad to 4][f32 payload]
(mirrors web/src/lib/protocol/frames.ts).
"""

import json
import re
import struct
from dataclasses import dataclass

FRAME_MAGIC = 0x31544347
MAX_TENSOR_BYTES = 8 * 1024 * 1024
MAX_STAGES = 5

_MSG_ID = re.compile(r"^[A-Za-z0-9]+:\d+:\d+:[ag]:\d+$")


class ProtocolError(ValueError):
    """A peer sent a malformed or out-of-contract frame."""


@dataclass(frozen=True)
class TensorHeader:
    run_id: str
    step: int
    mb: int
    msg_id: str
    type: str
    src: int
    dst: int
    shape: tuple[int, ...]


def parse_frame(data: bytes) -> tuple[dict, int]:
    """Returns (raw header dict, payload byte offset)."""
    if len(data) < 8:
        raise ProtocolError("frame too short")
    magic, header_len = struct.unpack_from("<II", data)
    if magic != FRAME_MAGIC:
        raise ProtocolError("bad frame magic")
    if 8 + header_len > len(data) or header_len > 4096:
        raise ProtocolError("bad header length")
    try:
        header = json.loads(data[8 : 8 + header_len])
    except ValueError as exc:
        raise ProtocolError("header is not valid JSON") from exc
    if not isinstance(header, dict):
        raise ProtocolError("header must be an object")
    return header, (8 + header_len + 3) & ~3


def _int(header: dict, key: str) -> int:
    value = header.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ProtocolError(f"header.{key} must be a non-negative integer")
    return value


def validate_tensor_frame(
    data: bytes,
    *,
    run_id: str,
    stages: int,
    steps: int,
    microbatches: int,
    expected_shape: tuple[int, int],
    sender_stage: int,
) -> TensorHeader:
    header, offset = parse_frame(data)
    if header.get("runId") != run_id:
        raise ProtocolError("run id mismatch")
    kind = header.get("type")
    if kind not in ("activation", "gradient"):
        raise ProtocolError("bad message type")
    if header.get("dtype") != "f32":
        raise ProtocolError("unsupported dtype")
    step, mb, src, dst = (
        _int(header, k) for k in ("step", "mb", "srcStage", "dstStage")
    )
    if step >= steps or mb >= microbatches:
        raise ProtocolError("step or microbatch out of range")
    if src >= stages or dst >= stages:
        raise ProtocolError("stage out of range")
    if src != sender_stage:
        raise ProtocolError(
            f"frame claims source stage {src} but was sent by stage {sender_stage}"
        )
    if dst - src != (1 if kind == "activation" else -1):
        raise ProtocolError(
            f"{kind} must move one stage {'downstream' if kind == 'activation' else 'upstream'}"
        )
    shape = header.get("shape")
    if not isinstance(shape, list) or tuple(shape) != expected_shape:
        raise ProtocolError(f"unexpected tensor shape {shape}")
    payload_bytes = len(data) - offset
    if (
        payload_bytes != expected_shape[0] * expected_shape[1] * 4
        or payload_bytes > MAX_TENSOR_BYTES
    ):
        raise ProtocolError("payload size does not match shape")
    msg_id = header.get("msgId")
    if not isinstance(msg_id, str) or not _MSG_ID.match(msg_id):
        raise ProtocolError("bad message id")
    return TensorHeader(run_id, step, mb, msg_id, kind, src, dst, tuple(shape))


# ---- data-parallel exchange -------------------------------------------------------------

EXCHANGE_CODES = {"param_grad": "p", "weights_sync": "w", "checksum": "c"}
# Relay chunks are capped well under MAX_TENSOR_BYTES so one slow receiver never holds much.
MAX_EXCHANGE_CHUNK_BYTES = 4 * 1024 * 1024
_MSG_ID_EXCHANGE = re.compile(r"^[A-Za-z0-9]+:\d+:[pwc]:\d+:\d+$")


@dataclass(frozen=True)
class ExchangeHeader:
    run_id: str
    step: int
    type: str
    msg_id: str
    src: int
    relay_to: tuple[int, ...]
    chunk: int
    chunks: int
    offset: int
    total_values: int


def _expected_values(kind: str, param_count: int, tensor_count: int) -> int:
    return {
        "param_grad": param_count,
        "weights_sync": 3 * param_count,
        "checksum": tensor_count,
    }[kind]


def _relay_targets(header: dict, src: int, replicas: int) -> tuple[int, ...]:
    if header.get("dstStage") != -1:
        raise ProtocolError(
            "frames through the coordinator must be relay fan-out (dstStage -1)"
        )
    to = header.get("relayTo")
    if (
        not isinstance(to, list)
        or not to
        or len(set(to)) != len(to)
        or any(isinstance(r, bool) or not isinstance(r, int) for r in to)
        or any(not 0 <= r < replicas or r == src for r in to)
    ):
        raise ProtocolError("relayTo must list distinct other replicas")
    return tuple(to)


def validate_exchange_frame(
    data: bytes,
    *,
    run_id: str,
    replicas: int,
    steps: int,
    param_count: int,
    tensor_count: int,
    sender_replica: int,
    gradient_dtype: str = "f32",
) -> ExchangeHeader:
    header, offset = parse_frame(data)
    if header.get("runId") != run_id:
        raise ProtocolError("run id mismatch")
    kind = header.get("type")
    if kind not in EXCHANGE_CODES:
        raise ProtocolError("bad message type")
    dtype = gradient_dtype if kind == "param_grad" else "f32"
    if header.get("dtype") != dtype:
        raise ProtocolError(f"unsupported dtype (expected {dtype})")
    value_bytes = 2 if dtype == "bf16" else 4
    step, src, chunk, chunks, start, total = (
        _int(header, k)
        for k in ("step", "srcStage", "chunk", "chunks", "offset", "totalValues")
    )
    # Gradients exist for steps 0..steps-1; resync and the final checksum round may use `steps`.
    if step > steps or (kind == "param_grad" and step == steps):
        raise ProtocolError("step out of range")
    if src != sender_replica:
        raise ProtocolError(
            f"frame claims replica {src} but was sent by replica {sender_replica}"
        )
    relay_to = _relay_targets(header, src, replicas)
    if total != _expected_values(kind, param_count, tensor_count):
        raise ProtocolError("totalValues does not match the model")
    if chunks < 1 or chunk >= chunks:
        raise ProtocolError("bad chunk index")
    payload_bytes = len(data) - offset
    if payload_bytes <= 0 or payload_bytes % value_bytes:
        raise ProtocolError(f"payload is not {dtype} values")
    if payload_bytes > MAX_EXCHANGE_CHUNK_BYTES:
        raise ProtocolError("chunk exceeds the 4 MB relay limit")
    if start + payload_bytes // value_bytes > total:
        raise ProtocolError("payload runs past the end")
    msg_id = header.get("msgId")
    expected = f"{run_id}:{step}:{EXCHANGE_CODES[kind]}:{src}:{chunk}"
    if (
        not isinstance(msg_id, str)
        or not _MSG_ID_EXCHANGE.match(msg_id)
        or msg_id != expected
    ):
        raise ProtocolError("msgId does not match the header")
    return ExchangeHeader(
        run_id, step, kind, msg_id, src, relay_to, chunk, chunks, start, total
    )
