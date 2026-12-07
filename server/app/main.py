"""HTTP + WebSocket transport. Thin by design: authentication, JSON/binary framing and socket
draining live here; all room behaviour is in room.py.

Secrets travel in the first WebSocket message, never in the URL, so they stay out of access logs.
"""

import asyncio
import io
import json
import os

from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from app.room import AuthError, Participant, Room, RoomFullError, RoomRegistry

# Control frames stay bounded. Hosts send large corpora in ordered chunks.
MAX_JSON_BYTES = 1024 * 1024
HELLO_TIMEOUT_S = 10.0
# WebSocket handshakes bypass CORS, so the Origin header is checked explicitly.
ALLOWED_ORIGINS = [
    o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()
]

app = FastAPI(title="gpu-collab coordinator")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS or ["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
registry = RoomRegistry()


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True, "rooms": len(registry.rooms)}


@app.post("/api/rooms")
def create_room() -> dict:
    room = registry.create()
    return {
        "roomId": room.id,
        "joinSecret": room.join_secret,
        "hostToken": room.host_token,
    }


def _room_for(
    room_id: str, secret: str | None, host_token: str | None, host_only: bool
) -> Room:
    room = registry.get(room_id)
    if room is None:
        raise HTTPException(404, "room not found")
    authorised = room.is_host_token(host_token) or (
        not host_only and secret is not None and _secret_ok(room, secret)
    )
    if not authorised:
        raise HTTPException(403, "not authorised")
    return room


def _secret_ok(room: Room, secret: str) -> bool:
    try:
        room.check_secret(secret)
        return True
    except AuthError:
        return False


@app.get("/api/rooms/{room_id}/log.jsonl", response_class=PlainTextResponse)
def combined_log(
    room_id: str, x_host_token: str | None = Header(default=None)
) -> PlainTextResponse:
    room = _room_for(room_id, None, x_host_token, host_only=True)
    return PlainTextResponse(room.export_jsonl(), media_type="application/x-ndjson")


@app.get("/api/rooms/{room_id}/benchmarks")
def benchmarks(
    room_id: str,
    x_room_secret: str | None = Header(default=None),
    x_host_token: str | None = Header(default=None),
) -> dict:
    room = _room_for(room_id, x_room_secret, x_host_token, host_only=False)
    return {"runs": room.benchmarks}


async def _writer(ws: WebSocket, p: Participant) -> None:
    while True:
        item = await p.outbox.get()
        if isinstance(item, (bytes, bytearray)):
            await ws.send_bytes(bytes(item))
        else:
            await ws.send_text(json.dumps(item, separators=(",", ":")))
        p.sent(item)


async def _handshake(ws: WebSocket, room: Room) -> Participant | None:
    try:
        hello = json.loads(await asyncio.wait_for(ws.receive_text(), HELLO_TIMEOUT_S))
        if hello.get("t") != "hello":
            raise ValueError("first message must be hello")
        room.check_secret(str(hello.get("secret", "")))
        is_host = room.is_host_token(hello.get("hostToken"))
        return room.add_participant(
            str(hello.get("name", "anon")), str(hello.get("clientId", ""))[:64], is_host
        )
    except RoomFullError as exc:
        await ws.send_text(
            json.dumps({"t": "error", "code": "room_full", "message": str(exc)})
        )
    except AuthError:
        await ws.send_text(
            json.dumps(
                {"t": "error", "code": "bad_secret", "message": "wrong room secret"}
            )
        )
    except WebSocketDisconnect:
        return None
    except (TimeoutError, ValueError):
        await ws.send_text(
            json.dumps({"t": "error", "code": "bad_hello", "message": "invalid hello"})
        )
    await ws.close(code=4001)
    return None


@app.websocket("/ws/{room_id}")
async def ws_endpoint(ws: WebSocket, room_id: str) -> None:
    origin = ws.headers.get("origin")
    if ALLOWED_ORIGINS and origin not in ALLOWED_ORIGINS:
        await ws.close(code=4003)
        return
    await ws.accept()
    room = registry.get(room_id)
    if room is None:
        await ws.send_text(
            json.dumps({"t": "error", "code": "no_room", "message": "room not found"})
        )
        await ws.close(code=4004)
        return
    p = await _handshake(ws, room)
    if p is None:
        return
    writer = asyncio.create_task(_writer(ws, p))
    p.send_json({"t": "welcome", "id": p.id, "host": p.is_host, "roomId": room.id})
    p.send_json(room.snapshot())
    if p.is_host:
        p.send_json({"t": "log", "events": room.log.tail(1000)})
    uploaded_corpus = io.StringIO()
    reason = "closed"
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                await room.handle_binary(p, message["bytes"])
            elif message.get("text") is not None:
                if len(message["text"]) > MAX_JSON_BYTES:
                    p.send_json(
                        {
                            "t": "error",
                            "code": "too_large",
                            "message": "message too large",
                        }
                    )
                    continue
                try:
                    payload = json.loads(message["text"])
                except ValueError:
                    p.send_json(
                        {"t": "error", "code": "bad_json", "message": "invalid JSON"}
                    )
                    continue
                if not isinstance(payload, dict):
                    continue
                if p.is_host and payload.get("t") == "corpus_chunk":
                    chunk = payload.get("text")
                    if isinstance(chunk, str):
                        if payload.get("first") is True:
                            uploaded_corpus = io.StringIO()
                        uploaded_corpus.write(chunk)
                    continue
                if (
                    p.is_host
                    and payload.get("uploadedCorpus") is True
                    and payload.get("t") in ("set_config", "start", "sweep")
                    and isinstance(payload.get("config"), dict)
                ):
                    payload["config"]["corpus"] = uploaded_corpus.getvalue()
                room.handle_json(p, payload)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        reason = f"server error: {type(exc).__name__}"
        raise
    finally:
        writer.cancel()
        room.remove_participant(p, reason)
