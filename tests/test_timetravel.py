import json
import math

import pytest
import torch
import torch.nn.functional as F

import neuralsurgeon as ns
from neuralsurgeon.store import list_runs
from neuralsurgeon.zoo import _data, mlp


def _setup(lr):
    x, y = _data()
    x = x * 3

    def batch_at(step):
        j = (step % 8) * 64
        return x[j : j + 64], y[j : j + 64]

    def train_step(model, opt, batch):
        xb, yb = batch
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss

    torch.manual_seed(0)
    model = mlp(depth=4, hidden=128)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    return model, opt, train_step, batch_at


def _record(runs, steps=40):
    model, opt, train_step, batch_at = _setup(3.0)
    losses = {}
    with ns.inspect(
        model, opt, run="explode", runs_dir=runs, snapshot_every=3, keep_snapshots=100, verbose=False, analyze=False
    ) as s:
        for i in range(steps):
            losses[i] = train_step(model, opt, batch_at(i)).item()
    return s.path, losses, model, opt, train_step, batch_at


def test_bisect_and_counterfactual(runs):
    path, losses, model, opt, train_step, batch_at = _record(runs)
    run = ns.Run(path)
    nan_step = run.first_nonfinite_step()
    assert nan_step is not None

    rp = ns.Replay(path, model, opt, train_step, batch_at)
    bad = rp.bisect()
    assert bad.step is not None
    # the step where weights first go non-finite is the recorded first NaN step (or its loss shows it one step later)
    assert nan_step <= bad.step <= nan_step + 1

    # exact replay of a healthy stretch
    snap = rp.snapshots[0]
    res = rp.run(snap + 1, snap + 4, record=False)
    for s, l in res.losses.items():
        assert l == losses[s]

    # counterfactual: a lower lr avoids the blow-up
    fix = rp.run(snap + 1, nan_step + 5, changes={"lr": 0.1})
    assert all(math.isfinite(v) for v in fix.losses.values())
    assert fix.run is not None and fix.run.meta["replay"]["changes"]
    # lr restored afterwards
    assert opt.param_groups[0]["lr"] == 3.0

    names = [str(p) for p in list_runs(runs)]
    assert any("replays" in n and "lr-0.1" in n for n in names)


def test_verify_and_bisect_reporting(runs):
    path, losses, model, opt, train_step, batch_at = _record(runs)
    rp = ns.Replay(path, model, opt, train_step, batch_at)

    v = rp.verify(1, 10)
    assert v.status == "exact" and v.compared == 10 and v.first_mismatch is None

    bad = rp.bisect()
    assert bad.reproduced and bad.monotone and bad.interval[0] == bad.last_good_snapshot + 1
    assert bad.first_bad_snapshot is not None and bad.step <= bad.first_bad_snapshot

    # replaying with the wrong data: verify says so, and bisect reports "not reproduced"
    x0, y0 = batch_at(0)
    wrong = ns.Replay(path, model, opt, train_step, lambda s: (x0 * 0, y0))
    v2 = wrong.verify(1, 10)
    assert v2.status == "diverged" and v2.first_mismatch == 1
    with pytest.raises(ns.ReplayMismatchError, match="batch_at"):
        wrong.bisect(record=False)
    b2 = wrong.bisect(record=False, precheck=False)
    assert not b2.reproduced and b2.step is None and any("did not reproduce" in n for n in b2.notes)

    # a predicate that needs the loss: snapshots can't be judged, replay from the start
    def loss_high(model, opt, loss):
        return None if loss is None else loss > 50

    b3 = rp.bisect(loss_high, record=False)
    assert b3.interval[0] == rp.snapshots[0] + 1 and any("needs a loss" in n for n in b3.notes)
    assert b3.reproduced and losses[b3.step] > 50 and all(losses[k] <= 50 for k in range(rp.snapshots[0] + 1, b3.step))


def test_experiment_arms_from_one_snapshot(runs):
    path, losses, model, opt, train_step, batch_at = _record(runs)
    rp = ns.Replay(path, model, opt, train_step, batch_at)
    snap = rp.snapshots[0]
    start = snap + 1
    horizon = ns.Run(path).first_nonfinite_step() - start + 3  # past the recorded explosion
    res = ns.experiment(
        rp,
        {"frozen": {"lr_scale": 0.0}, "huge": {"lr": 1e6}, "lr/10": {"lr_scale": 0.1}},
        start=start,
        horizon=horizon,
        seeds=[0, 1],
    )
    assert set(res.arms) == {"control", "frozen", "huge", "lr/10"}
    assert res.arms["huge"].diverged == 2  # blows up on every seed
    assert res.arms["control"].diverged == 2  # the recorded run explodes too (lr=3.0)
    assert res.arms["lr/10"].diverged == 0
    assert res.best() in ("lr/10", "frozen")
    d = res.delta("lr/10")
    assert d == {
        "mean": d["mean"],
        "per_seed": [],
        "better_in": 2,
        "worse_in": 0,
        "of": 2,
        "failed": 0,
    }  # survived; control did not
    assert any("deterministic" in n for n in res.notes)  # nothing random in this loop
    assert "control" in res.table() and res.to_dict()["arms"]["lr/10"]["diverged"] == 0
    # the model is back at the snapshot, and the control matches the original run
    r0 = rp.run(start, start, record=False)
    assert r0.losses[start] == losses[start]

    # eval_fn picks the metric; record=True leaves replay runs for the UI
    x, y = batch_at(0)
    res2 = ns.experiment(
        rp,
        {"lr/10": {"lr_scale": 0.1}},
        start=start,
        horizon=3,
        control=False,
        eval_fn=lambda m: F.cross_entropy(m(x), y).item(),
        record=True,
    )
    assert res2.metric == "eval" and res2.arms["lr/10"].runs[0].eval is not None
    assert res2.arms["lr/10"].runs[0].run_path is not None


def test_experiment_keeps_other_arms_when_one_raises(runs):
    path, losses, model, opt, train_step, batch_at = _record(runs)
    rp = ns.Replay(path, model, opt, train_step, batch_at)
    start = rp.snapshots[0] + 1
    names = [n for n, _ in model.named_modules() if n and not any(True for _ in model.get_submodule(n).children())]
    # freezing every layer leaves nothing to train: the train step's backward() raises
    res = ns.experiment(rp, {"freeze_all": {"freeze": names}, "lr/10": {"lr_scale": 0.1}}, start=start, horizon=3)
    bad = res.arms["freeze_all"]
    assert bad.failed == 1 and bad.runs[0].error.startswith("RuntimeError")
    assert res.arms["lr/10"].failed == 0 and res.arms["lr/10"].runs[0].losses  # the next arm still ran
    assert res.delta("freeze_all")["failed"] == 1 and res.delta("freeze_all")["of"] == 0  # not compared
    assert res.best() != "freeze_all"
    assert any("freeze_all failed" in n for n in res.notes)
    d = res.to_dict()
    assert d["arms"]["freeze_all"]["runs"][0]["error"] and d["arms"]["freeze_all"]["runs"][0]["status"] == "failed"
    assert d["arms"]["lr/10"]["runs"][0]["status"] == "ok"
    assert d["arms"]["freeze_all"]["value"] is None and d["arms"]["freeze_all"]["delta"]["mean"] is None
    json.dumps(d, allow_nan=False)  # strict JSON: no NaN for the failed arm
    assert "failed" in res.table()
    assert all(p.requires_grad for p in model.parameters())  # the freeze was undone
    r0 = rp.run(start, start, record=False)  # and the model is back at the snapshot
    assert r0.losses[start] == losses[start]


def _healthy(runs, steps=12):
    model, opt, train_step, batch_at = _setup(0.05)
    with ns.inspect(model, opt, run="ok", runs_dir=runs, snapshot_every=3, verbose=False, analyze=False) as s:
        for i in range(steps):
            train_step(model, opt, batch_at(i))
    return ns.Replay(s.path, model, opt, train_step, batch_at), model, opt


def test_what_if_changes_apply_and_undo(runs):
    rp, model, opt = _healthy(runs)
    snap = rp.snapshots[0]

    # freeze: the named layer doesn't move during the replay; requires_grad comes back
    rp.restore(snap + 1)
    w0 = model[0].weight.detach().clone()
    rp.run(snap + 1, snap + 4, changes={"freeze": "0"}, record=False)
    assert torch.equal(model[0].weight, w0)
    assert all(p.requires_grad for p in model.parameters())

    # clip_grad_norm: with the gradient clipped to ~0, one SGD step moves the weights
    # by the momentum term alone (p -= lr * 0.9 * buf); the hook is removed afterwards
    rp.restore(snap + 1)
    expect = [p.detach() - 0.05 * 0.9 * opt.state[p]["momentum_buffer"] for p in model.parameters()]
    rp.run(snap + 1, snap + 1, changes={"clip_grad_norm": 1e-9}, record=False)
    for p, e in zip(model.parameters(), expect):
        torch.testing.assert_close(p.detach(), e, rtol=0, atol=1e-7)
    assert not opt._optimizer_step_pre_hooks

    # weight_decay and lr_scale are restored
    rp.run(snap + 1, snap + 2, changes={"weight_decay": 0.5, "lr_scale": 0.1}, record=False)
    assert opt.param_groups[0]["weight_decay"] == 0 and opt.param_groups[0]["lr"] == 0.05

    with pytest.raises(ValueError, match="unknown changes"):
        rp.run(snap + 1, snap + 2, changes={"momentum": 0.5}, record=False)


def test_server_lists_replays(runs):
    from neuralsurgeon.server import App

    rp, _, _ = _healthy(runs)
    rp.run(rp.snapshots[0] + 1, rp.snapshots[0] + 3, changes={"lr": 0.01})
    app = App(runs)
    data = app.run({"id": "ok"})
    assert len(data["replays"]) == 1
    rep = data["replays"][0]
    assert rep["replay"]["changes"] and len(rep["loss"]["steps"]) == 3  # start..stop inclusive
    child = app.run({"id": rep["id"]})
    assert child["parent"] == "ok"


def test_replay_example_runs(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    ex = Path(__file__).parent.parent / "examples" / "replay.py"
    out = subprocess.run([sys.executable, str(ex)], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert "VerifyResult(exact" in out.stdout and "first bad step" in out.stdout and "all finite: True" in out.stdout


def test_lr_change_survives_a_scheduler_in_replay(runs):
    """A replayed lr change must hold for the whole replay when train_step steps
    a scheduler (it used to be overwritten on the next scheduler step)."""
    x, y = _data()
    torch.manual_seed(0)
    model = mlp()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    seen = []

    def batch_at(step):
        j = (step % 8) * 64
        return x[j : j + 64], y[j : j + 64]

    def train_step(m, o, b):
        loss = F.cross_entropy(m(b[0]), b[1])
        o.zero_grad()
        loss.backward()
        seen.append(o.param_groups[0]["lr"])
        o.step()
        sched.step()
        return loss

    with ns.inspect(
        model,
        opt,
        run="sched",
        runs_dir=runs,
        snapshot_every=3,
        state={"scheduler": sched},
        verbose=False,
        analyze=False,
    ) as s:
        for i in range(10):
            train_step(model, opt, batch_at(i))
    rp = ns.Replay(s.path, model, opt, train_step, batch_at, state={"scheduler": sched})
    seen.clear()
    rp.run(4, 8, changes={"lr": 0.01}, record=False)
    assert seen[-5:] == pytest.approx([0.01] * 5)
    assert sched.base_lrs == [0.1] and opt.param_groups[0]["lr"] == pytest.approx(0.1)  # undone afterwards
    seen.clear()
    rp.run(4, 8, changes={"lr_scale": 0.5}, record=False)
    assert seen[-5:] == pytest.approx([0.05] * 5)
