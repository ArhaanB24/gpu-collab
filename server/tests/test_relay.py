"""Data-mode relay: fan-out only where the run's route table says relay, backpressure instead of
unbounded queues, and WebRTC signalling that stays inside the run and out of the logs."""

import asyncio

import pytest
from wsclient import DATA_CFG, exchange_frame, join_ready, start_data_run

from app import relay as relay_mod
from app.config import RunCfg
from app.room import Room

FRAME_VALUES = 1000  # 4000-byte payloads


def running_room(n: int) -> tuple[Room, list]:
    """A Room with an n-replica data run in 'running' state, all pairs relayed, no sockets."""
    room = Room("t")
    people = [room.add_participant(f"p{i}", f"c{i}", i == 0) for i in range(n)]
    for p in people:
        p.ready = True
    room._begin_run(people[0], RunCfg.model_validate(DATA_CFG), None, None)
    for p in people:
        others = {str(o): "relay" for o in range(n) if o != p.stage}
        room.handle_json(
            p,
            {
                "t": "stage_ready",
                "runId": room.run.run_id,
                "msPerMb": 10.0,
                "routes": others,
            },
        )
    assert room.state == "running"
    return room, people


def drain(p) -> None:
    while not p.outbox.empty():
        p.sent(p.outbox.get_nowait())


def test_slow_reader_pauses_sender(monkeypatch):
    async def scenario():
        room, (a, b) = running_room(2)
        drain(b)
        frames = [
            exchange_frame(
                room.run.run_id,
                0,
                0,
                [1],
                chunk=i,
                chunks=10,
                offset=i * FRAME_VALUES,
                n=FRAME_VALUES,
            )
            for i in range(5)
        ]
        bound = sum(len(f) for f in frames[:3])  # headers differ by a few bytes
        monkeypatch.setattr(relay_mod, "DATA_OUTBOX_BYTES", bound)
        for f in frames[:3]:
            await room.handle_binary(a, f)
        pending = asyncio.ensure_future(room.handle_binary(a, frames[3]))
        await asyncio.sleep(0.05)
        assert not pending.done(), (
            "sender should wait for the slow reader, not fail or queue more"
        )
        assert room.state == "running"
        assert b.queued_bytes <= bound
        drain(b)
        await asyncio.wait_for(pending, 1)
        assert b.queued_bytes == len(frames[3])
        room.cancel_tasks()

    asyncio.run(scenario())


def test_waiting_sender_is_released_when_the_run_ends(monkeypatch):
    async def scenario():
        room, (a, b) = running_room(2)
        drain(b)
        data = exchange_frame(room.run.run_id, 0, 0, [1], n=FRAME_VALUES)
        monkeypatch.setattr(relay_mod, "DATA_OUTBOX_BYTES", len(data))
        await room.handle_binary(a, data)
        pending = asyncio.ensure_future(room.handle_binary(a, data))
        await asyncio.sleep(0.05)
        room.fail_run(1, "timeout", "stalled")
        await asyncio.wait_for(pending, 1)
        room.cancel_tasks()

    asyncio.run(scenario())


def test_relay_fans_out_only_to_relay_to(env):
    client, room = env
    users = join_ready(client, room, 3)
    plans, _ = start_data_run(users)
    data = exchange_frame(plans[0]["runId"], 0, 0, [2])
    users[0].ws.send_bytes(data)
    assert users[2].until("bytes") == data
    users[1].send(t="ping", t0=1)
    assert users[1].until("pong")["t0"] == 1  # nothing binary arrived before the pong
    for u in users:
        u.close()


def test_bf16_run_relays_bf16_gradients(env):
    client, room = env
    users = join_ready(client, room, 2)
    plans, _ = start_data_run(users, cfg={**DATA_CFG, "gradientPrecision": "bf16"})
    data = exchange_frame(plans[0]["runId"], 0, 0, [1], n=15, dtype="bf16")
    users[0].ws.send_bytes(data)
    assert users[1].until("bytes") == data
    for u in users:
        u.close()


def test_relay_to_a_direct_routed_peer_is_a_violation(env):
    client, room = env
    users = join_ready(client, room, 2)
    plans, _ = start_data_run(users, routes={(0, 1): "direct"})
    users[0].ws.send_bytes(exchange_frame(plans[0]["runId"], 0, 0, [1]))
    failed = users[1].until("run_failed")
    assert failed["code"] == "protocol_violation" and "directly" in failed["message"]
    for u in users:
        u.close()


def test_weights_sync_only_from_replica_zero(env):
    client, room = env
    users = join_ready(client, room, 2)
    plans, _ = start_data_run(users)
    users[1].ws.send_bytes(
        exchange_frame(plans[0]["runId"], 0, 1, [0], kind="weights_sync", chunks=10)
    )
    assert users[0].until("run_failed")["code"] == "protocol_violation"
    for u in users:
        u.close()


def test_rtc_signal_forwarded_only_within_run(env):
    client, room = env
    users = join_ready(client, room, 3)
    users[0].send(t="start", config=DATA_CFG, devices=[users[0].id, users[1].id])
    users[0].until("plan")
    users[1].until("plan")
    users[0].send(t="rtc_signal", to=1, kind="offer", payload="sdp-offer-text")
    got = users[1].until("rtc_signal")
    assert got == {
        "t": "rtc_signal",
        "from": 0,
        "kind": "offer",
        "payload": "sdp-offer-text",
    }
    users[2].send(t="rtc_signal", to=0, kind="offer", payload="x")  # not in the run
    assert users[2].until("error")["code"] == "bad_signal"
    for u in users:
        u.close()


@pytest.mark.parametrize(
    "msg",
    [
        {"kind": "offer", "payload": "x" * 65_537},
        {"kind": "bye", "payload": "x"},
        {"kind": "offer", "payload": 5},
    ],
)
def test_rtc_signal_rejects_bad_messages(env, msg):
    client, room = env
    users = join_ready(client, room, 2)
    users[0].send(t="start", config=DATA_CFG, devices=None)
    users[0].until("plan")
    users[0].send(t="rtc_signal", to=1, **msg)
    assert users[0].until("error")["code"] == "bad_signal"
    for u in users:
        u.close()


def test_rtc_signal_never_logged(env, client_log=None):
    client, room = env
    users = join_ready(client, room, 2)
    users[0].send(t="start", config=DATA_CFG, devices=None)
    users[0].until("plan")
    users[1].until("plan")
    users[0].send(
        t="rtc_signal", to=1, kind="candidate", payload="candidate:1 192.168.1.20 udp"
    )
    users[1].until("rtc_signal")
    log = client.get(
        f"/api/rooms/{room['roomId']}/log.jsonl",
        headers={"x-host-token": room["hostToken"]},
    ).text
    assert "192.168.1.20" not in log and "candidate:1" not in log
    for u in users:
        u.close()
