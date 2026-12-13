import threading
import time

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import neuralsurgeon as ns
from neuralsurgeon.cli import main
from neuralsurgeon.zoo import _data, mlp

X, Y = _data(n=512)


def batch(i):
    j = (i % 8) * 64
    return X[j : j + 64], Y[j : j + 64]


def train_step(model, opt, b):
    loss = F.cross_entropy(model(b[0]), b[1])
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss


def make(lr=0.1, momentum=0.0, seed=0, **kw):
    torch.manual_seed(seed)
    m = mlp(**kw)
    return m, torch.optim.SGD(m.parameters(), lr=lr, momentum=momentum)


def session(m, opt, runs, **kw):
    kw.setdefault("verbose", False)
    kw.setdefault("analyze", False)
    s = ns.Session(m, opt, run="r", runs_dir=runs, **kw).start()
    s.surgeon.poll_interval = 0
    return s


def test_freeze_scale_clip_undo(runs):
    m, opt = make()
    ref_m, ref_opt = make()
    s = session(m, opt, runs)
    try:
        train_step(m, opt, batch(0))
        train_step(ref_m, ref_opt, batch(0))

        r = s.surgeon.apply({"op": "freeze", "params": ["0"]})
        assert r["ok"] and r["params"] == 2
        w0 = m[0].weight.detach().clone()
        w2 = m[2].weight.detach().clone()
        train_step(m, opt, batch(1))
        assert torch.equal(m[0].weight, w0)
        assert not torch.equal(m[2].weight, w2)

        # lr_scale 0.5 on plain SGD halves the update exactly
        s.surgeon.apply({"op": "undo", "id": r["id"]})
        r2 = s.surgeon.apply({"op": "lr_scale", "value": 0.5, "params": "2."})
        before = m[2].weight.detach().clone()
        g_opt = torch.optim.SGD(m.parameters(), lr=0.0)  # just to compute a reference grad
        xb, yb = batch(2)
        loss = F.cross_entropy(m(xb), yb)
        g_opt.zero_grad()
        loss.backward()
        expected = before - 0.5 * 0.1 * m[2].weight.grad
        opt.step()
        s.step()
        assert torch.allclose(m[2].weight, expected, atol=1e-6)
        s.surgeon.apply({"op": "undo", "id": r2["id"]})

        # clip bounds the update norm of the selected params
        s.surgeon.apply({"op": "clip", "max_norm": 1e-3, "params": ["4"]})
        before = torch.cat([p.detach().flatten().clone() for p in m[4].parameters()])
        train_step(m, opt, batch(3))
        after = torch.cat([p.detach().flatten() for p in m[4].parameters()])
        assert (after - before).norm() <= 0.1 * 1e-3 * 1.001

        bad = s.surgeon.apply({"op": "freeze", "params": ["nope"]})
        assert not bad["ok"] and "no parameters match" in bad["message"]
        assert not s.surgeon.apply({"op": "explode"})["ok"]
        assert not s.surgeon.apply({"op": "lr", "value": "fast"})["ok"]
    finally:
        s.close()
    ev = [e for e in ns.Run(s.path).events if e["type"] == "surgery"]
    assert [e["op"] for e in ev][:4] == ["freeze", "undo", "lr_scale", "undo"]


def test_lr_and_weight_decay(runs):
    m, opt = make()
    s = session(m, opt, runs)
    try:
        r = s.surgeon.apply({"op": "lr", "value": 0.01})
        assert opt.param_groups[0]["lr"] == 0.01 and r["prev"] == [0.1]
        s.surgeon.apply({"op": "weight_decay", "value": 1e-4})
        assert opt.param_groups[0]["weight_decay"] == 1e-4
        s.surgeon.apply({"op": "undo", "id": r["id"]})
        assert opt.param_groups[0]["lr"] == 0.1
    finally:
        s.close()


def test_stop_and_inbox(runs):
    m, opt = make()
    with ns.inspect(m, opt, run="live", runs_dir=runs, verbose=False, analyze=False) as s:
        s.surgeon.poll_interval = 0
        s.surgeon.heartbeat_interval = 0
        results = {}

        def remote():
            while ns.surgery.live(s.path) is None:
                time.sleep(0.01)
            results["lr"] = ns.surgery.send(s.path, {"op": "lr", "value": 0.05}, timeout=10)
            results["stop"] = ns.surgery.send(s.path, {"op": "stop"}, timeout=10)

        t = threading.Thread(target=remote)
        t.start()
        for i in range(100000):
            train_step(m, opt, batch(i))
            time.sleep(0.002)
    t.join()  # StopTraining leaves the with-block early
    assert results["lr"]["ok"] and opt.param_groups[0]["lr"] == 0.05
    assert results["stop"]["ok"]
    run = ns.Run(s.path)
    assert run.meta["status"] == "ok" and run.meta["steps"] < 100000
    assert run.snapshots() and run.snapshots()[-1] == run.meta["steps"] - 1
    assert not (s.path / "control" / "live.json").exists()


def test_reinit_dead_preserves_function():
    torch.manual_seed(0)
    m = mlp(depth=3, hidden=64)
    with torch.no_grad():
        m[2].bias.fill_(-4.0)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    sg = ns.surgery.Surgeon(m, opt).attach()
    for i in range(3):
        train_step(m, opt, batch(i))
    xb, _ = batch(5)
    with torch.no_grad():
        dead_before = (m[:4](xb) <= 0).all(0).sum().item()
    assert dead_before > 10
    assert sg.apply({"op": "reinit_dead", "module": "3"})["ok"]
    m(batch(3)[0])  # the batch it watches
    with torch.no_grad():
        out_before = m(xb)
    sg.boundary(4)
    rec = next(h for h in sg.history if h["op"] == "reinit_apply")
    assert rec["ok"] and rec["plan"]["producer"] == "2" and rec["plan"]["consumer"] == "4", rec
    assert rec["count"] >= dead_before - 5
    with torch.no_grad():
        assert torch.allclose(m(xb), out_before, atol=1e-5)  # outgoing weights are zero
        dead_after = (m[:4](xb) <= 0).all(0).sum().item()
        assert m[4].weight[:, rec["units"]].abs().sum() == 0
        assert opt.state[m[2].weight]["exp_avg"][rec["units"]].abs().sum() == 0
    assert dead_after < dead_before / 2
    sg.close()


def test_fp32_under_autocast():
    m = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))
    sg = ns.surgery.Surgeon(m)
    x = torch.randn(4, 8)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert m[0](x).dtype == torch.bfloat16
    r = sg.apply({"op": "fp32", "module": "0"})
    assert r["ok"]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert m[0](x).dtype == torch.float32
        assert m[2](x).dtype == torch.bfloat16
    sg.apply({"op": "undo", "id": r["id"]})
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert m[0](x).dtype == torch.bfloat16
    assert "forward" not in m[0].__dict__


def test_replay_reproduces_surgery(runs):
    m, opt = make(lr=0.05, momentum=0.9, depth=3, hidden=64)
    with torch.no_grad():
        m[2].bias.fill_(-3.0)
    losses = {}
    with ns.inspect(
        m, opt, run="surg", runs_dir=runs, snapshot_every=5, keep_snapshots=10, verbose=False, analyze=False
    ) as s:
        sg = s.surgeon
        for i in range(25):
            if i == 3:
                sg.submit({"op": "lr_scale", "value": 0.1, "params": ["0"]})
            if i == 7:
                sg.submit({"op": "lr", "value": 0.02})
                sg.submit({"op": "reinit_dead", "module": "3"})
            if i == 9:
                sg.submit({"op": "clip", "max_norm": 0.5})
            if i == 13:
                sg.submit({"op": "undo", "id": "s1"})
            losses[i] = train_step(m, opt, batch(i)).item()
    ev = [e for e in ns.Run(s.path).events if e["type"] == "surgery"]
    assert {e["op"] for e in ev} >= {"lr_scale", "lr", "reinit_apply", "clip", "undo"}
    assert all(e["ok"] for e in ev), ev

    m2, opt2 = make(lr=0.05, momentum=0.9, depth=3, hidden=64)
    rp = ns.Replay(s.path, m2, opt2, train_step, batch)
    for start in (1, 6, 11, 16):  # from snapshots before and after each intervention
        res = rp.run(start, 24, record=False)
        assert res.losses == {k: losses[k] for k in range(start, 25)}, start
    rec = rp.run(6, 12)
    assert any(e.get("replayed") for e in rec.run.events if e["type"] == "surgery")


def test_cli_and_server(runs, capsys):
    from neuralsurgeon.server import App

    m, opt = make()
    s = session(m, opt, runs)
    s.surgeon.heartbeat_interval = 0
    try:
        train_step(m, opt, batch(0))
        assert main(["surgery", str(s.path)]) == 0
        assert "running, step 1" in capsys.readouterr().out
        app = App(runs)
        listed = {r["id"]: r for r in app.runs({})}
        assert listed["r"]["status"] == "running"
        assert app.run({"id": "r"})["live"]["step"] == 1

        def pump():
            for i in range(1, 400):
                train_step(m, opt, batch(i))
                time.sleep(0.005)
                if opt.param_groups[0]["lr"] == 0.2:
                    break

        t = threading.Thread(target=pump)
        t.start()
        res = app.surgery({"id": "r", "command": {"op": "lr", "value": 0.2}})
        t.join()
        assert res["ok"], res
    finally:
        s.close()
    assert ns.Run(s.path).meta["status"] == "ok"
    assert main(["surgery", str(s.path), "lr", "value=0.1", "--no-wait"]) == 0


def test_pause_resume_holds_training_and_times_commands(runs):
    m, opt = make()
    s = session(m, opt, runs)
    s.surgeon.heartbeat_interval = 0
    steps_done = []

    def loop():
        for i in range(6):
            train_step(m, opt, batch(i))
            steps_done.append(i)

    try:
        train_step(m, opt, batch(0))
        t0 = time.time()
        res = ns.surgery.send(s.path, {"op": "pause"}, wait=False)
        assert res is None
        t = threading.Thread(target=loop)
        t.start()
        deadline = time.time() + 10
        while not (ns.surgery.live(s.path) or {}).get("paused") and time.time() < deadline:
            time.sleep(0.02)
        live = ns.surgery.live(s.path)
        assert live["paused"]
        held = len(steps_done)
        time.sleep(0.3)
        assert len(steps_done) == held  # nothing runs while paused
        assert ns.surgery.send(s.path, {"op": "lr", "value": 0.05}, timeout=10)["ok"]  # applies while paused
        r = ns.surgery.send(s.path, {"op": "resume"}, timeout=10)
        assert r["ok"] and r["requested_at"] >= t0 and r["applied_at"] >= r["requested_at"]
        t.join(10)
        assert len(steps_done) == 6 and opt.param_groups[0]["lr"] == 0.05
        assert not s.surgeon.apply({"op": "resume"})["ok"]  # not paused
    finally:
        s.close()
    ev = [e for e in ns.open(s.path).events if e["type"] == "surgery"]
    assert [e["op"] for e in ev] == ["pause", "lr", "resume", "resume"]
    assert all("applied_at" in e for e in ev)


def test_unfreeze_capture_snapshot(runs):
    m, opt = make()
    s = session(m, opt, runs, profile="light")
    try:
        sg = s.surgeon
        train_step(m, opt, batch(0))

        # freeze zeroes the layer's updates; unfreeze lets it move again
        assert sg.apply({"op": "freeze", "params": ["0"]})["ok"]
        w = m[0].weight.detach().clone()
        train_step(m, opt, batch(1))
        assert torch.equal(m[0].weight, w)
        r = sg.apply({"op": "unfreeze", "params": ["0"]})
        assert r["ok"] and len(r["undid"]) == 1
        train_step(m, opt, batch(2))
        assert not torch.equal(m[0].weight, w)
        assert not sg.apply({"op": "unfreeze", "params": ["0"]})["ok"]  # nothing frozen any more

        # capture: full-resolution recording for N steps, then back to the profile
        assert s.stats_every == 10
        r = sg.apply({"op": "capture", "steps": 2})
        assert r["ok"] and s.stats_every == 1 and s.weight_every == 1
        for i in range(3, 7):
            train_step(m, opt, batch(i))
        assert s.stats_every == 10 and s.weight_every == 10
        assert not any(x.op == "capture" for x in sg.active.values())

        r = sg.apply({"op": "snapshot"})
        assert r["ok"] and (s.path / r["file"]).exists()
    finally:
        s.close()


def _dead_cnn():
    from neuralsurgeon.zoo import _images, cnn

    torch.manual_seed(0)
    m = cnn()
    with torch.no_grad():
        m[3].bias[:12].fill_(-20.0)  # channels 0-11 of the second conv never fire
    return m, _images()


def test_reinit_dead_conv_targets_channels():
    m, (x, y) = _dead_cnn()
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    sg = ns.surgery.Surgeon(m, opt).attach()
    for i in range(3):
        train_step(m, opt, (x[i * 64 : (i + 1) * 64], y[i * 64 : (i + 1) * 64]))
    assert sg.apply({"op": "reinit_dead", "module": "4"})["ok"]
    m(x[:64])  # the batch it watches
    sg.boundary(4)
    rec = next(h for h in sg.history if h["op"] == "reinit_apply")
    assert rec["ok"], rec
    assert rec["plan"]["producer"] == "3" and rec["plan"]["units"] == 16
    assert rec["units"] == list(range(12))  # exactly the dead channels, not width columns
    with torch.no_grad():
        assert (m[3].bias[:12] > -20).all()  # re-initialized
        assert (m[:5](x[:64]) > 0).flatten(2).any(-1).any(0)[:12].sum() > 0
    sg.close()


def test_reinit_dead_refuses_unit_mismatch(monkeypatch):
    m, (x, y) = _dead_cnn()
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    sg = ns.surgery.Surgeon(m, opt).attach()
    # pretend the channel dim was misidentified (width instead of channels)
    monkeypatch.setattr(ns.surgery.S, "channel_dim_for", lambda module, out, layout=None: -1)
    before = {k: v.detach().clone() for k, v in m.named_parameters()}
    assert sg.apply({"op": "reinit_dead", "module": "4"})["ok"]
    m(x[:64])
    sg.boundary(1)
    rec = next(h for h in sg.history if h["op"] == "reinit_apply")
    assert not rec["ok"] and "not re-initializing" in rec["message"], rec
    for k, v in m.named_parameters():  # (BN running stats move with any forward pass)
        assert torch.equal(v, before[k]), k
    sg.close()


def test_reinit_units_validates_plan_before_mutating():
    import pytest

    m, _ = _dead_cnn()
    sg = ns.surgery.Surgeon(m)
    good = {"module": "4", "producer": "3", "norms": [], "consumer": "7", "units": 16}
    before = {k: v.detach().clone() for k, v in m.state_dict().items()}
    bad_cases = [
        ({**good, "units": 8}, [0]),  # plan from another model
        ({**good, "producer": "nope"}, [0]),
        ({**good, "producer": "4"}, [0]),  # not a Linear/Conv
        ({**good, "consumer": "0"}, [0]),  # first conv takes 3 channels, not 16
        ({**good, "norms": ["4"]}, [0]),  # a ReLU is not a norm
        (good, [16]),  # out of range
        (good, [-1]),
        (good, [1, 1]),
        (good, [True]),
        ({"producer": "3"}, [0]),  # malformed
    ]
    for plan, units in bad_cases:
        with pytest.raises(ns.surgery.SurgeryError):
            sg.reinit_units(plan, units)
    for k, v in m.state_dict().items():
        assert torch.equal(v, before[k]), k
    assert sg.reinit_units(good, [0, 5])["count"] == 2


def test_replayed_lr_needs_matching_param_groups():
    m, opt = make()
    sg = ns.surgery.Surgeon(m, opt)
    r = sg.apply({"op": "lr", "value": 0.5, "prev": [0.1, 0.1]}, replay=True)
    assert not r["ok"] and "param groups" in r["message"], r
    assert opt.param_groups[0]["lr"] != 0.5


def test_lr_op_survives_scheduler(tmp_path):
    """A registered LR scheduler must not undo an ``lr`` operation on its next
    step (it used to recompute lr from base_lrs and put the old rate back)."""
    torch.manual_seed(0)
    m = nn.Linear(4, 1)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 ** (s // 2))
    lrs = []
    with ns.inspect(m, optimizer=opt, run="r", runs_dir=tmp_path, state={"scheduler": sched}, verbose=False) as s:
        for step in range(6):
            if step == 2:
                r = s.surgeon.apply({"op": "lr", "value": 0.01})
                assert "scheduler" in r["message"]
                lr_at_op = opt.param_groups[0]["lr"]
            m(torch.randn(2, 4)).sum().backward()
            opt.step()
            sched.step()
            opt.zero_grad()
            lrs.append(opt.param_groups[0]["lr"])
        assert lr_at_op == 0.01
        # the schedule halves every 2 steps from the new value instead of returning to 0.1-based rates
        assert lrs[2:] == pytest.approx([0.01, 0.005, 0.005, 0.0025])
        u = s.surgeon.apply({"op": "undo", "id": r["id"]})
        assert u.get("ok", True) and sched.base_lrs == [0.1]
