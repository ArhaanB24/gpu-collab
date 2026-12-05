"""Coordinator data mode: replica planning, route reconciliation, progress-based stall detection,
checksum-verified completion and the relay's mode rules."""

import time

import pytest
from wsclient import (
    DATA_CFG,
    TENSOR_COUNT,
    Client,
    exchange_frame,
    frame,
    join_ready,
    start_data_run,
)

from app import runs


def close_all(users):
    for u in users:
        u.close()


def test_data_plan_message_and_replica_order(env):
    client, room = env
    users = join_ready(client, room, 3)
    users[0].send(t="start", config=DATA_CFG, devices=None)
    plans = [u.until("plan") for u in users]
    assert [p["replica"] for p in plans] == [0, 1, 2]
    assert all(p["mode"] == "data" and p["replicas"] == 3 for p in plans)
    assert plans[0]["devices"] == [u.id for u in users]
    close_all(users)


def test_data_mode_rejects_fewer_microbatches_than_devices(env):
    client, room = env
    users = join_ready(client, room, 3)
    users[0].send(t="start", config={**DATA_CFG, "microbatches": 2}, devices=None)
    err = users[0].until("error")
    assert (
        err["code"] == "cannot_plan"
        and "at least one microbatch per device" in err["message"]
    )
    close_all(users)


def test_route_reconciliation_direct_only_if_both_agree(env):
    client, room = env
    users = join_ready(client, room, 3)
    users[0].send(t="start", config=DATA_CFG, devices=None)
    plans = [u.until("plan") for u in users]
    reports = [
        {"1": "direct", "2": "direct"},
        {"0": "direct", "2": "relay"},
        {"0": "relay", "1": "relay"},
    ]
    for u, p, rep, ms in zip(users, plans, reports, [10.0, 20.0, 30.0]):
        u.send(t="stage_ready", runId=p["runId"], msPerMb=ms, routes=rep)
    go = users[2].until("go")
    assert go["routes"] == [[0, 1, "direct"], [0, 2, "relay"], [1, 2, "relay"]]
    assert go["msPerMb"] == [10.0, 20.0, 30.0]
    close_all(users)


def test_progress_prevents_stall_and_silence_fails_with_timeout(env, monkeypatch):
    monkeypatch.setattr(runs, "STALL_POLL_S", 0.05)
    monkeypatch.setattr(runs, "data_stall_timeout", lambda params: 0.4)
    client, room = env
    users = join_ready(client, room, 2)
    plans, _ = start_data_run(users)
    for step in range(5):
        time.sleep(0.15)
        for u in users:
            u.send(t="progress", runId=plans[0]["runId"], step=step)
    time.sleep(0.2)
    assert room_state(client, room) == "running"
    failed = users[0].until("run_failed")
    assert failed["code"] == "timeout"
    close_all(users)


def test_stall_over_direct_links_names_no_device(env, monkeypatch):
    # Direct traffic is invisible to the coordinator, so "silent longest" would be a guess.
    monkeypatch.setattr(runs, "STALL_POLL_S", 0.05)
    monkeypatch.setattr(runs, "data_stall_timeout", lambda params: 0.2)
    client, room = env
    users = join_ready(client, room, 2)
    start_data_run(users, routes={(0, 1): "direct"})
    failed = users[0].until("run_failed")
    assert failed["code"] == "timeout" and failed["stage"] is None
    assert "silent longest" not in failed["message"]
    close_all(users)


def room_state(client, room):
    probe = Client(client, room, "observer")
    state = probe.until("lobby")["state"]
    probe.close()
    return state


def finish_all(users, plans, checksums):
    for u, p, cs in zip(users, plans, checksums):
        u.send(t="finished", runId=p["runId"], checksum=cs)


def test_finished_checksums_match_completes_run(env):
    client, room = env
    users = join_ready(client, room, 2)
    plans, _ = start_data_run(users)
    finish_all(users, plans, [[1.0] * TENSOR_COUNT, [1.00001] * TENSOR_COUNT])
    assert users[1].until("run_complete")["t"] == "run_complete"
    close_all(users)


def test_finished_checksum_mismatch_fails_divergence(env):
    client, room = env
    users = join_ready(client, room, 2)
    plans, _ = start_data_run(users)
    finish_all(users, plans, [[1.0] * TENSOR_COUNT, [2.0] * TENSOR_COUNT])
    failed = users[0].until("run_failed")
    assert failed["code"] == "divergence" and failed["stage"] == 1
    close_all(users)


def test_data_mode_benchmark_summary(env):
    client, room = env
    users = join_ready(client, room, 2)
    plans, _ = start_data_run(users)
    for step in range(2):
        for r, u in enumerate(users):
            stats = {
                "step": step,
                "computeMs": 50.0 + 30 * r,
                "waitMs": 1.0,
                "transferMs": 2.0,
                "wallMs": 100.0,
                "bytesSent": 1000.0,
                "bytesRecv": 1000.0,
                "syncMs": 20.0,
                "resyncs": 0,
            }
            if r == 0:
                stats["loss"] = 3.0 - step
            u.send(t="step_stats", runId=plans[0]["runId"], stats=stats)
    finish_all(users, plans, [[1.0] * TENSOR_COUNT] * 2)
    bench = users[0].until("run_complete")["benchmark"]
    assert bench["mode"] == "data"
    assert bench["limitingStage"] == 1
    assert bench["totalBytesPerStep"] == 2000.0
    assert bench["meanSyncMs"] == 20.0
    assert bench["lastLoss"] == 2.0
    assert bench["exchange"] == "f32 gradients every step"
    close_all(users)


def test_pipeline_frames_rejected_in_data_mode(env):
    client, room = env
    users = join_ready(client, room, 2)
    plans, _ = start_data_run(users)
    users[0].ws.send_bytes(frame(plans[0]["runId"], 0, 0, "activation", 0, 1))
    assert users[1].until("run_failed")["code"] == "protocol_violation"
    close_all(users)


def test_exchange_frames_rejected_in_pipeline_mode(env):
    client, room = env
    users = join_ready(client, room, 2)
    users[0].send(
        t="start", config=DATA_CFG | {"parallelism": "pipeline"}, devices=None
    )
    plans = [u.until("plan") for u in users]
    for u, p in zip(users, plans):
        u.send(t="stage_ready", runId=p["runId"])
    for u in users:
        u.until("go")
    users[0].ws.send_bytes(exchange_frame(plans[0]["runId"], 0, 0, [1]))
    assert users[1].until("run_failed")["code"] == "protocol_violation"
    close_all(users)


def test_relayed_chunk_reaches_its_targets(env):
    client, room = env
    users = join_ready(client, room, 3)
    plans, _ = start_data_run(users)
    data = exchange_frame(plans[0]["runId"], 0, 0, [1, 2])
    users[0].ws.send_bytes(data)
    assert users[1].until("bytes") == data and users[2].until("bytes") == data
    close_all(users)


def test_disconnect_mid_exchange_fails_run(env):
    client, room = env
    users = join_ready(client, room, 3)
    plans, _ = start_data_run(users)
    users[1].ws.send_bytes(
        exchange_frame(plans[0]["runId"], 0, 1, [0, 2], chunk=0, chunks=2, n=16)
    )
    users[1].close()
    failed = users[0].until("run_failed")
    assert failed["stage"] == 1 and failed["deviceId"] == users[1].id
    close_all([users[0], users[2]])


@pytest.mark.parametrize("bad", [{"msPerMb": -1}, {"routes": "nope"}])
def test_bad_stage_ready_is_ignored_with_error(env, bad):
    client, room = env
    users = join_ready(client, room, 2)
    users[0].send(t="start", config=DATA_CFG, devices=None)
    p = users[0].until("plan")
    users[1].until("plan")
    users[0].send(
        t="stage_ready",
        runId=p["runId"],
        **({"msPerMb": 10.0, "routes": {"1": "relay"}} | bad),
    )
    assert users[0].until("error")["code"] == "bad_stage_ready"
    close_all(users)


def test_lobby_previews_replicas_for_a_data_config(env):
    client, room = env
    users = join_ready(client, room, 2)
    users[0].send(t="set_config", config=DATA_CFG)
    lobby = users[1].until("lobby")
    while not lobby["config"]:
        lobby = users[1].until("lobby")
    assert lobby["config"]["parallelism"] == "data"
    assert lobby["preview"] == [
        {"replica": 0, "deviceId": users[0].id},
        {"replica": 1, "deviceId": users[1].id},
    ]
    close_all(users)


def test_does_not_fit_fails_before_start_and_keeps_devices_ready(env):
    client, room = env
    users = join_ready(client, room, 2)
    users[0].send(t="start", config=DATA_CFG, devices=None)
    plan = users[1].until("plan")
    users[0].until("plan")
    users[1].send(
        t="gpu_error",
        runId=plan["runId"],
        code="does_not_fit",
        message="model does not fit on test GPU",
    )
    failed = users[0].until("run_failed")
    assert failed["code"] == "does_not_fit" and failed["deviceId"] == users[1].id
    lobby = users[0].until("lobby")
    assert all(p["ready"] for p in lobby["participants"])
    close_all(users)


def test_diverged_fails_the_run_without_blaming_a_device(env):
    client, room = env
    users = join_ready(client, room, 2)
    plans, _ = start_data_run(users)
    users[1].send(
        t="gpu_error",
        runId=plans[1]["runId"],
        code="diverged",
        message="training diverged at step 3",
    )
    failed = users[0].until("run_failed")
    assert failed["code"] == "diverged"
    assert failed["stage"] is None and failed["deviceId"] is None
    assert "lost its GPU" not in failed["message"]
    lobby = users[0].until("lobby")
    assert all(p["ready"] for p in lobby["participants"])
    close_all(users)


def test_peer_lost_fails_the_run_naming_the_peer(env):
    client, room = env
    users = join_ready(client, room, 2)
    plans, _ = start_data_run(users, routes={(0, 1): "direct"})
    users[0].send(t="peer_lost", runId=plans[0]["runId"], peer=1)
    failed = users[0].until("run_failed")
    assert failed["code"] == "disconnect" and failed["stage"] == 1
    close_all(users)


def test_invalid_direct_frame_blames_the_sender(env):
    client, room = env
    users = join_ready(client, room, 2)
    plans, _ = start_data_run(users, routes={(0, 1): "direct"})
    users[0].send(t="peer_lost", runId=plans[0]["runId"], peer=1, reason="bad lossSum")
    failed = users[0].until("run_failed")
    assert failed["code"] == "protocol_violation" and failed["stage"] == 1
    assert "bad lossSum" in failed["message"]
    close_all(users)


def test_invalid_relayed_frame_also_blames_the_sender(env):
    client, room = env
    users = join_ready(client, room, 2)
    plans, _ = start_data_run(users)
    users[1].send(t="peer_lost", runId=plans[1]["runId"], peer=0, reason="bad checksum")
    failed = users[0].until("run_failed")
    assert failed["code"] == "protocol_violation" and failed["stage"] == 0
    close_all(users)


def test_peer_lost_for_a_relayed_pair_is_ignored(env):
    client, room = env
    users = join_ready(client, room, 2)
    plans, _ = start_data_run(users)
    users[0].send(t="peer_lost", runId=plans[0]["runId"], peer=1)
    users[0].send(t="ping", t0=7)
    assert users[0].until("pong")["t0"] == 7
    assert room_state(client, room) == "running"
    close_all(users)
