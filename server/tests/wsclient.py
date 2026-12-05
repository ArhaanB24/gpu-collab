"""Shared WebSocket test client and fixtures for coordinator tests (sync TestClient)."""

import json
import struct

from app.protocol import FRAME_MAGIC

CORPUS = "".join(chr(0x41 + i) for i in range(40)) * 5
CFG = {
    "model": {
        "vocab": 40,
        "dModel": 16,
        "seqLen": 8,
        "initStd": 0.02,
        "layers": [
            {"type": "attention", "heads": 2},
            {"type": "mlp", "hidden": 32},
            {"type": "conv", "kernel": 3},
            {"type": "attention", "heads": 4},
            {"type": "mlp", "hidden": 16},
            {"type": "conv", "kernel": 2},
        ],
    },
    "microbatchSize": 1,
    "microbatches": 4,
    "steps": 2,
    "seed": 1,
    "lr": 0.01,
    "adamEps": 1e-3,
    "corpus": CORPUS,
}
PINNED_PARAM_COUNT = 5536
SHAPE = [8, 16]


def frame(run_id, step, mb, kind, src, dst, shape=SHAPE, nvals=None):
    n = nvals if nvals is not None else shape[0] * shape[1]
    header = {
        "runId": run_id,
        "step": step,
        "mb": mb,
        "msgId": f"{run_id}:{step}:{mb}:{kind[0]}:{src}",
        "type": kind,
        "srcStage": src,
        "dstStage": dst,
        "shape": shape,
        "dtype": "f32",
    }
    raw = json.dumps(header).encode()
    pad = (8 + len(raw) + 3) & ~3
    return (
        struct.pack("<II", FRAME_MAGIC, len(raw))
        + raw
        + b"\0" * (pad - 8 - len(raw))
        + b"\0" * (4 * n)
    )


class Client:
    def __init__(self, client, room, name, host=False):
        self.ctx = client.websocket_connect(f"/ws/{room['roomId']}")
        self.ws = self.ctx.__enter__()
        self.ws.send_text(
            json.dumps(
                {
                    "t": "hello",
                    "secret": room["joinSecret"],
                    "name": name,
                    "clientId": name,
                    **({"hostToken": room["hostToken"]} if host else {}),
                }
            )
        )
        self.welcome = self.until("welcome")
        self.id = self.welcome["id"]

    def send(self, **msg):
        self.ws.send_text(json.dumps(msg))

    def until(self, kind):
        for _ in range(200):
            m = self.ws.receive()
            if m.get("bytes") is not None:
                if kind == "bytes":
                    return m["bytes"]
                continue
            data = json.loads(m["text"])
            if data.get("t") == kind:
                return data
        raise AssertionError(f"no {kind}")

    def close(self):
        self.ctx.__exit__(None, None, None)


def join_ready(client, room, n):
    users = [Client(client, room, f"u{i}", host=(i == 0)) for i in range(n)]
    for u in users:
        u.send(t="ready", caps={"vendor": "test"}, telemetry=True)
    return users


# f32 so frame helpers can send plain float32 payloads; bf16 runs are tested explicitly.
DATA_CFG = {**CFG, "parallelism": "data", "gradientPrecision": "f32"}
# CFG's model: 5 fixed tensors + attention 6 + mlp 6 + conv 4, twice.
TENSOR_COUNT = 37


def exchange_frame(
    run_id,
    step,
    src,
    relay_to,
    *,
    chunk=0,
    chunks=1,
    offset=0,
    n=16,
    kind="param_grad",
    total=None,
    dtype="f32",
):
    code = {"param_grad": "p", "weights_sync": "w", "checksum": "c"}[kind]
    expected = {
        "param_grad": PINNED_PARAM_COUNT,
        "weights_sync": 3 * PINNED_PARAM_COUNT,
        "checksum": TENSOR_COUNT,
    }
    header = {
        "runId": run_id,
        "step": step,
        "type": kind,
        "msgId": f"{run_id}:{step}:{code}:{src}:{chunk}",
        "dtype": dtype,
        "srcStage": src,
        "dstStage": -1,
        "relayTo": relay_to,
        "chunk": chunk,
        "chunks": chunks,
        "offset": offset,
        "totalValues": total if total is not None else expected[kind],
    }
    raw = json.dumps(header).encode()
    pad = (8 + len(raw) + 3) & ~3
    return (
        struct.pack("<II", FRAME_MAGIC, len(raw))
        + raw
        + b"\0" * (pad - 8 - len(raw))
        + b"\0" * ((2 if dtype == "bf16" else 4) * n)
    )


def start_data_run(users, cfg=DATA_CFG, routes=None, ms=None):
    """Starts a data-mode run; every pair reports `routes[(a, b)]` (default relay) from both ends."""
    users[0].send(t="start", config=cfg, devices=None)
    plans = [u.until("plan") for u in users]
    n = len(users)
    for u, p in zip(users, plans):
        me = p["replica"]
        report = {
            str(o): (routes or {}).get((min(me, o), max(me, o)), "relay")
            for o in range(n)
            if o != me
        }
        u.send(
            t="stage_ready",
            runId=p["runId"],
            msPerMb=(ms or [10.0] * n)[me],
            routes=report,
        )
    gos = [u.until("go") for u in users]
    return plans, gos
