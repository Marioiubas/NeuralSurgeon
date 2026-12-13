"""Watch mode (detectors while training, hold for review) and the MCP surgery policy."""

from __future__ import annotations

import json
import threading
import time

import pytest
import torch
import torch.nn.functional as F
from test_mcp import Client

import neuralsurgeon as ns
from neuralsurgeon.mcp import SurgeryPolicy, Tools
from neuralsurgeon.zoo import _data, mlp


def _faulty_session(tmp_path, *, steps=60, blow_up_at=15, watch=None, run="w"):
    """SGD on the zoo MLP; the loss is multiplied by 1e39 at one step (inf)."""
    torch.manual_seed(0)
    m = mlp()
    opt = torch.optim.SGD(m.parameters(), 0.05)
    x, y = _data()
    s = ns.Session(m, opt, run=run, runs_dir=tmp_path, verbose=False, analyze=False, watch=watch).start()
    s.surgeon.poll_interval = 0
    s.surgeon.heartbeat_interval = 0
    done = threading.Event()
    err: list[BaseException] = []

    def train():
        try:
            for i in range(steps):
                loss = F.cross_entropy(m(x[:64]), y[:64])
                if i == blow_up_at:
                    loss = loss * torch.tensor(float("inf"))
                opt.zero_grad()
                loss.backward()
                for p in m.parameters():
                    if p.grad is not None:
                        p.grad.nan_to_num_(0.0, 0.0, 0.0)  # keep the weights usable after the fault
                opt.step()
        except BaseException as e:
            err.append(e)
        finally:
            done.set()

    t = threading.Thread(target=train, daemon=True)
    return s, t, done, err, opt


def _wait(cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        v = cond()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError("timed out")


def test_watch_holds_for_review_until_resume(tmp_path):
    s, t, done, err, opt = _faulty_session(tmp_path, watch={"every": 5, "timeout": 30})
    t.start()
    try:
        info = _wait(lambda: (ns.surgery.live(s.path) or {}).get("review"))
        assert any(f["detector"] == "nonfinite" for f in info["findings"])
        held = s.step_idx
        time.sleep(0.3)
        assert s.step_idx == held and not done.is_set()  # really waiting
        assert ns.surgery.send(s.path, {"op": "lr", "value": 0.01})["ok"]
        assert ns.surgery.send(s.path, {"op": "resume"})["ok"]
        _wait(done.is_set)
    finally:
        s.close()
    assert not err, err
    assert opt.param_groups[0]["lr"] == 0.01
    events = [json.loads(line) for line in (s.path / "events.jsonl").read_text().splitlines()]
    assert any(e["type"] == "watch_finding" for e in events)
    ops = [e.get("op") for e in events if e["type"] == "surgery"]
    assert ops[:3] == ["pause", "lr", "resume"]


def test_watch_timeout_continues(tmp_path):
    s, t, done, err, _ = _faulty_session(tmp_path, watch={"every": 5, "timeout": 0.3})
    t.start()
    _wait(done.is_set)
    s.close()
    assert not err
    assert s.step_idx == 60
    assert any(h["op"] == "review_timeout" for h in s.surgeon.history)


def test_watch_without_pause_only_logs(tmp_path):
    s, t, done, err, _ = _faulty_session(tmp_path, watch={"every": 5, "pause": False})
    t.start()
    _wait(done.is_set)
    s.close()
    events = [json.loads(line) for line in (s.path / "events.jsonl").read_text().splitlines()]
    assert sum(e["type"] == "watch_finding" for e in events) >= 1
    assert not any(e.get("op") == "pause" for e in events)


def test_watch_config_validation(tmp_path):
    m = mlp()
    for bad in ({"every": 0}, {"severity": "fatal"}, {"on_timeout": "explode"}, {"nope": 1}, {"timeout": 0}):
        with pytest.raises(ValueError):
            ns.Session(m, None, runs_dir=tmp_path, watch=bad)


POLICY = {
    "ops": {"lr_scale": {"value": [0.01, 1.0]}, "clip": {"max_norm": [0.1, 10]}, "pause": {}, "resume": {}},
    "params": ["*lora_*"],
    "max_interventions": 2,
}


def test_policy_check():
    p = SurgeryPolicy(POLICY)
    assert p.check("lr_scale", {"value": 0.1, "params": ["*lora_A*"]}, "loss spiking", 0) == []
    assert any("not allowed" in x for x in p.check("lr", {"value": 0.1}, "r", 0))
    assert any(
        "outside the allowed range" in x for x in p.check("lr_scale", {"value": 5, "params": "*lora_B*"}, "r", 0)
    )
    assert any("must name params" in x for x in p.check("clip", {"max_norm": 1.0}, "r", 0))
    assert any("outside the allowed" in x for x in p.check("clip", {"max_norm": 1.0, "params": "embed"}, "r", 0))
    assert any("reason" in x for x in p.check("resume", {}, "", 0))
    assert any("limit" in x for x in p.check("lr_scale", {"value": 0.5, "params": "*lora_*"}, "r", 2))
    assert p.check("resume", {}, "r", 2) == []  # pause/resume are not counted
    with pytest.raises(ValueError):
        SurgeryPolicy({"ops": {"lr": {"value": [1, 0]}}})
    with pytest.raises(ValueError):
        SurgeryPolicy({"opz": {}})


def test_policy_enforced_and_journaled_over_mcp(tmp_path):
    # trains until the test stops it, so a slow MCP subprocess (CI with coverage) still finds a live run
    s, t, done, err, opt = _faulty_session(tmp_path, steps=10**7, blow_up_at=10**9, run="live")
    pol = tmp_path / "policy.json"
    pol.write_text(json.dumps({"ops": {"lr": {"value": [1e-4, 0.02]}, "resume": {}}, "max_interventions": 1}))
    t.start()
    _wait(lambda: ns.surgery.live(s.path))
    c = Client(tmp_path, "--allow-surgery", "--policy", str(pol))
    try:
        c.rpc("initialize", {"protocolVersion": "2024-11-05"})
        names = {x["name"] for x in c.rpc("tools/list")["result"]["tools"]}
        assert {"surgery", "propose_intervention", "get_journal", "get_policy"} <= names
        pol_out, _ = c.call("get_policy")
        assert pol_out["policy"]["max_interventions"] == 1
        msg, iserr = c.call("surgery", run="live", op="lr", args={"value": 0.5}, reason="too high")
        assert iserr and "outside the allowed range" in msg
        msg, iserr = c.call("surgery", run="live", op="lr", args={"value": 0.01})
        assert iserr and "reason is required" in msg
        res, iserr = c.call(
            "surgery", run="live", op="lr", args={"value": 0.01}, reason="test", evidence={"loss": [1, 2]}
        )
        assert not iserr and res["ok"], res
        msg, iserr = c.call("surgery", run="live", op="lr", args={"value": 0.001}, reason="again")
        assert iserr and "limit" in msg
        prop, _ = c.call("propose_intervention", run="live", op="clip", args={"max_norm": 1}, reason="maybe")
        assert prop["decision"] == "proposed" and not prop["would_be_allowed"]
        journal, _ = c.call("get_journal", run="live")
        assert [e["decision"] for e in journal] == [
            "rejected_by_policy",
            "rejected_by_policy",
            "applied",
            "rejected_by_policy",
            "proposed",
        ]
        assert journal[2]["evidence"] == {"loss": [1, 2]}
    finally:
        c.close()
        s.surgeon.stop_requested = True
        t.join(20)
        s.close()
    assert opt.param_groups[0]["lr"] == 0.01


def test_read_only_server_can_propose(tmp_path):
    (tmp_path / "r").mkdir()
    tools = Tools(tmp_path)
    out = tools.propose_intervention("r", "lr", {"value": 0.1}, "reason")
    assert out["decision"] == "proposed" and out["would_be_allowed"] is False
    with pytest.raises(PermissionError):
        tools.surgery("r", "lr", {"value": 0.1}, "reason")
    assert len(tools.get_journal("r")) == 1


def test_live_reader_ignores_stats_of_undescribed_tensors(tmp_path):
    """Statistics written before tensors.json lists their tensor (a live run)
    must not crash the detectors (nonfinite raised IndexError before)."""
    s, t, done, err, _ = _faulty_session(tmp_path, steps=20, blow_up_at=5)
    t.start()
    _wait(done.is_set)
    s.close()
    tj = s.path / "tensors.json"
    tensors = json.loads(tj.read_text())
    tj.write_text(json.dumps(tensors[: len(tensors) // 2]))
    run = ns.Run(s.path)
    assert run.undescribed_rows > 0
    found = ns.analysis.analyze(run, write=False)
    assert not any("failed" in f["title"] for f in found)
    assert any(f["detector"] == "nonfinite" and f["severity"] == "error" for f in found)


def test_read_only_server_checks_proposals_against_policy(tmp_path):
    (tmp_path / "r").mkdir()
    pol = SurgeryPolicy({"ops": {"lr": {"value": [1e-6, 1e-3]}}})
    tools = Tools(tmp_path, policy=pol)
    ok = tools.propose_intervention("r", "lr", {"value": 2e-4}, "restore the steady rate")
    assert ok["policy_allows"] and not ok["surgery_enabled"] and not ok["would_be_allowed"]
    bad = tools.propose_intervention("r", "lr", {"value": 0.5}, "too high")
    assert not bad["policy_allows"] and bad["policy_problems"]


def test_cli_accepts_policy_without_surgery(tmp_path, monkeypatch, capsys):
    import io
    import sys

    from neuralsurgeon.cli import main

    (tmp_path / "pol.json").write_text('{"ops": {"lr": {"value": [0, 1]}}}')
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n'))
    main(["mcp", str(tmp_path), "--policy", str(tmp_path / "pol.json")])
    assert "propose_intervention" in capsys.readouterr().out
