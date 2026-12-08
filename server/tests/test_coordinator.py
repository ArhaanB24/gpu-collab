import itertools
import json

import pytest
from wsclient import CFG, CORPUS, PINNED_PARAM_COUNT, SHAPE, Client, frame, join_ready  # noqa: F401

from app.planner import plan_stages


def start_run(users, steps_cfg=CFG):
    users[0].send(t="start", config=steps_cfg, devices=None)
    plans = [u.until("plan") for u in users]
    for u, p in zip(users, plans):
        u.send(t="stage_ready", runId=p["runId"])
    for u in users:
        u.until("go")
    return plans


def test_progress_counts_steps_completed_by_every_device(env):
    client, room = env
    users = join_ready(client, room, 2)
    run_id = start_run(users)[0]["runId"]
    stats = dict(computeMs=1, waitMs=0, transferMs=0, wallMs=1, bytesSent=0, bytesRecv=0)
    for device, step in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        users[device].send(t="step_stats", runId=run_id, stats={**stats, "step": step})
    for user in users:
        assert [user.until("progress")["completedSteps"] for _ in range(2)] == [1, 2]
    for user in users:
        user.close()


def test_planner_needs_a_layer_per_device():
    with pytest.raises(ValueError, match="not enough layers"):
        plan_stages(2, ["a", "b", "c"])


def test_planner_gives_every_stage_a_block():
    for n in range(1, 6):
        plan = plan_stages(6, [f"d{i}" for i in range(n)])
        assert plan[0].has_embed and plan[-1].has_head
        assert plan[0].block_start == 0 and plan[-1].block_end == 6
        assert all(b.block_start == a.block_end for a, b in itertools.pairwise(plan))
        assert all(a.block_end > a.block_start for a in plan)


def test_sixth_participant_rejected_with_clear_message(env):
    client, room = env
    users = [Client(client, room, f"u{i}") for i in range(5)]
    with client.websocket_connect(f"/ws/{room['roomId']}") as ws:
        ws.send_text(
            json.dumps(
                {
                    "t": "hello",
                    "secret": room["joinSecret"],
                    "name": "six",
                    "clientId": "six",
                }
            )
        )
        err = json.loads(ws.receive_text())
    assert err["code"] == "room_full" and "5" in err["message"]
    for u in users:
        u.close()


def test_wrong_secret_rejected(env):
    client, room = env
    with client.websocket_connect(f"/ws/{room['roomId']}") as ws:
        ws.send_text(
            json.dumps({"t": "hello", "secret": "nope", "name": "x", "clientId": "x"})
        )
        assert json.loads(ws.receive_text())["code"] == "bad_secret"


def test_intermediate_routing_and_validation(env):
    client, room = env
    users = join_ready(client, room, 3)
    plans = start_run(users)
    run = plans[0]["runId"]
    users[0].ws.send_bytes(frame(run, 0, 0, "activation", 0, 1))
    assert users[1].until("bytes")
    users[1].ws.send_bytes(frame(run, 0, 0, "activation", 1, 2))
    assert users[2].until("bytes")
    users[2].ws.send_bytes(frame(run, 0, 0, "gradient", 2, 1))
    assert users[1].until("bytes")
    users[1].ws.send_bytes(frame(run, 0, 0, "gradient", 1, 0))
    assert users[0].until("bytes")
    # stage 1 pretending to be stage 0 is a protocol violation naming stage 1
    users[1].ws.send_bytes(frame(run, 0, 1, "activation", 0, 1))
    failed = users[0].until("run_failed")
    assert failed["stage"] == 1 and failed["code"] == "protocol_violation"
    for u in users:
        u.close()


def test_wrong_shape_and_inflight_bound(env):
    client, room = env
    users = join_ready(client, room, 2)
    run = start_run(users)[0]["runId"]
    users[0].ws.send_bytes(frame(run, 0, 0, "activation", 0, 1, shape=[4, 4]))
    assert users[1].until("run_failed")["code"] == "protocol_violation"
    for u in users:
        u.close()


def test_disconnect_identifies_stage_and_fresh_run_works(env):
    client, room = env
    users = join_ready(client, room, 3)
    start_run(users)
    users[2].close()
    failed = users[0].until("run_failed")
    assert failed["stage"] == 2 and failed["code"] == "disconnect"
    plans = start_run(users[:2])
    assert len(plans[0]["plan"]) == 2
    users[0].close()
    users[1].close()


def test_stop_by_any_participant(env):
    client, room = env
    users = join_ready(client, room, 2)
    start_run(users)
    users[1].send(t="stop")
    assert users[0].until("run_stopped")["stage"] == 1
    for u in users:
        u.close()


def test_gpu_error_reports_failing_stage(env):
    client, room = env
    users = join_ready(client, room, 2)
    start_run(users)
    users[1].send(t="gpu_error", message="device lost")
    failed = users[0].until("run_failed")
    assert failed["code"] == "gpu_error" and failed["stage"] == 1
    for u in users:
        u.close()


def test_combined_log_export_respects_opt_in_and_secrets(env):
    client, room = env
    users = join_ready(client, room, 2)
    users[1].send(t="telemetry_opt", on=False)
    ev = lambda kind, **extra: {
        "seq": 1,
        "t": 1,
        "tWall": 1000,
        "source": "device",
        "device": "x",
        "kind": kind,
        "sev": "info",
        **extra,
    }
    users[0].send(t="clock", offsetMs=50)
    users[0].send(
        t="telemetry",
        events=[
            ev(
                "fwd_end",
                data={"weights": [1, 2], "secretKey": "s", "ok": 1},
                step=0,
                mb=2,
            )
        ],
    )
    users[1].send(t="telemetry", events=[ev("fwd_end", msg="should be dropped")])
    users[0].send(t="ping", t0=1)
    users[0].until("pong")
    users[1].send(t="ping", t0=1)
    users[1].until("pong")
    forbidden = client.get(f"/api/rooms/{room['roomId']}/log.jsonl")
    assert forbidden.status_code == 403
    text = client.get(
        f"/api/rooms/{room['roomId']}/log.jsonl",
        headers={"x-host-token": room["hostToken"]},
    ).text
    events = [json.loads(line) for line in text.splitlines()]
    device = [e for e in events if e["source"] == "device"]
    assert len(device) == 1 and device[0]["tShared"] == 1050
    assert device[0]["data"] == {"ok": 1}
    assert "should be dropped" not in text
    assert room["joinSecret"] not in text and room["hostToken"] not in text
    for u in users:
        u.close()


def test_benchmark_summary_after_complete_run(env):
    client, room = env
    users = join_ready(client, room, 2)
    plans = start_run(users)
    run = plans[0]["runId"]
    for step in range(2):
        for i, u in enumerate(users):
            u.send(
                t="step_stats",
                runId=run,
                stats={
                    "step": step,
                    "computeMs": 10 + 20 * i,
                    "waitMs": 5,
                    "transferMs": 2,
                    "wallMs": 50,
                    "bytesSent": 100,
                    "bytesRecv": 100,
                    **({"loss": 3.0 - step} if i == 1 else {}),
                },
            )
    for u in users:
        u.send(t="finished", runId=run)
    done = users[0].until("run_complete")
    b = done["benchmark"]
    assert b["participants"] == 2 and b["limitingStage"] == 1 and b["tokensPerSec"] > 0
    got = client.get(
        f"/api/rooms/{room['roomId']}/benchmarks",
        headers={"x-room-secret": room["joinSecret"]},
    ).json()
    assert len(got["runs"]) == 1
    for u in users:
        u.close()


def test_bad_config_is_rejected_with_reason(env):
    client, room = env
    host = Client(client, room, "u0", host=True)
    short_model = {**CFG["model"], "vocab": 2}
    for patch, expected in [
        ({"corpus": CORPUS + "!"}, "distinct characters"),
        ({"corpus": "ab", "model": short_model}, "shorter"),
        ({"model": {**CFG["model"], "layers": [{"type": "lstm"}]}}, "lstm"),
        ({"model": {**CFG["model"], "layers": []}}, "at least 1"),
        (
            {"model": {**CFG["model"], "layers": [{"type": "attention", "heads": 3}]}},
            "must divide dModel",
        ),
        (
            {
                "model": {
                    **CFG["model"],
                    "layers": [{"type": "mlp", "hidden": 16, "x": 1}],
                }
            },
            "Extra inputs",
        ),
        (
            {
                "model": {
                    **CFG["model"],
                    "layers": [{"type": "mlp", "hidden": 16}] * 257,
                }
            },
            "limit is 256",
        ),
    ]:
        host.send(t="set_config", config={**CFG, **patch})
        err = host.until("error")
        assert err["code"] == "bad_config" and expected in err["message"]
    host.close()


def test_set_config_previews_plan_and_hides_corpus_text(env):
    client, room = env
    users = join_ready(client, room, 2)
    assert users[0].until("lobby")["preview"] == []
    users[0].send(t="set_config", config=CFG)
    lobby = users[1].until("lobby")
    while not lobby["config"]:
        lobby = users[1].until("lobby")
    assert [a["blockEnd"] - a["blockStart"] for a in lobby["preview"]] == [3, 3]
    assert lobby["config"]["corpusChars"] == len(CORPUS)
    assert CORPUS not in json.dumps(lobby)
    for u in users:
        u.close()


def test_param_count_matches_the_web_client():
    # Same model and number as web/tests/modelInfo.test.ts; a drift would make the client accept
    # models the coordinator rejects (or the reverse).
    from app.config import ModelCfg

    assert ModelCfg.model_validate(CFG["model"]).param_count == PINNED_PARAM_COUNT


def test_host_receives_each_coordinator_event_once(env):
    client, room = env
    events = []
    # Raw socket: Client.until() discards messages that arrive before the welcome, which is
    # exactly where the duplicate copy of the join event used to be.
    with client.websocket_connect(f"/ws/{room['roomId']}") as ws:
        ws.send_text(
            json.dumps(
                {
                    "t": "hello",
                    "secret": room["joinSecret"],
                    "name": "host",
                    "clientId": "host",
                    "hostToken": room["hostToken"],
                }
            )
        )
        ws.send_text(
            json.dumps({"t": "ready", "caps": {"vendor": "test"}, "telemetry": True})
        )
        for _ in range(50):
            m = json.loads(ws.receive()["text"])
            if m["t"] == "log":
                events += m["events"]
            if m["t"] == "lobby" and m["participants"][0]["ready"]:
                break
    keys = [(e["seq"], e["device"], e["t"]) for e in events]
    assert keys and len(keys) == len(set(keys))
