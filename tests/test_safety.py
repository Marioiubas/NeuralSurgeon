"""Fixes from the v0.2 audit: safe loading, full replay state, black box,
nested sessions, bounded writer."""

import random
import threading

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

import neuralsurgeon as ns
from neuralsurgeon import recorder
from neuralsurgeon.store import UntrustedFileError
from neuralsurgeon.zoo import _data, mlp

X, Y = _data(n=512)


class Evil:  # stands in for any non-tensor object in a pickle
    pass


def test_untrusted_checkpoint_needs_trust(tmp_path):
    m = mlp()
    good, bad = tmp_path / "good.pt", tmp_path / "bad.pt"
    torch.save(m.state_dict(), good)
    torch.save({"model": m.state_dict(), "extra": Evil()}, bad)
    ns.diff(str(good), str(good))
    with pytest.raises(UntrustedFileError):
        ns.diff(str(good), str(bad))
    assert ns.diff(str(good), str(bad), trust=True).params


def test_replay_restores_python_numpy_rng_and_scheduler(runs):
    """A loop that samples batches with random/numpy and steps an LR scheduler."""

    def batch_at(step):
        i = random.randrange(8) * 64
        j = int(np.random.randint(0, 2))
        return X[i : i + 64] * (1 + j), Y[i : i + 64]

    def setup():
        torch.manual_seed(0)
        m = mlp()
        opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9)
        return m, opt, torch.optim.lr_scheduler.StepLR(opt, step_size=4, gamma=0.5)

    def train_step(model, opt, b, sched):
        loss = F.cross_entropy(model(b[0]), b[1])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        return loss

    random.seed(1)
    np.random.seed(1)
    m, opt, sched = setup()
    losses = {}
    with ns.inspect(
        m,
        opt,
        run="rng",
        runs_dir=runs,
        snapshot_every=5,
        keep_snapshots=10,
        state={"sched": sched},
        verbose=False,
        analyze=False,
    ) as s:
        for i in range(20):
            losses[i] = train_step(m, opt, batch_at(i), sched).item()

    m2, opt2, sched2 = setup()
    rp = ns.Replay(s.path, m2, opt2, lambda mm, oo, b: train_step(mm, oo, b, sched2), batch_at, state={"sched": sched2})
    res = rp.run(11, 19, record=False)
    assert res.losses == {k: losses[k] for k in range(11, 20)}
    assert sched2.last_epoch == sched.last_epoch


def test_blackbox_flags_inputs_modified_in_place(runs):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    buf = torch.zeros(8, 4)  # a reused input buffer, like some prefetchers use
    with ns.inspect(m, opt, run="bb", runs_dir=runs, verbose=False, analyze=False) as s:
        for i in range(5):
            buf.copy_(torch.randn(8, 4) if i < 4 else torch.full((8, 4), float("nan")))
            loss = m(buf).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    bb = ns.Run(s.path).blackbox()
    flags = [b["modified_after_capture"] for b in bb["batches"]]
    assert flags[-1] is False and all(flags[:-1])  # earlier entries alias the same buffer


def test_nested_sessions_out_of_order_and_threads(tmp_path):
    orig = torch.Tensor.backward
    models = [nn.Linear(4, 2) for _ in range(2)]
    sess = [
        ns.Session(m, torch.optim.SGD(m.parameters(), 0.1), runs_dir=tmp_path, verbose=False, analyze=False).start()
        for m in models
    ]
    sess[0].close()  # outer closes first
    assert torch.Tensor.backward is recorder._backward
    loss = models[1](torch.randn(8, 4)).pow(2).mean()
    sess[1].optimizers[0].zero_grad()
    loss.backward()
    sess[1].optimizers[0].step()
    sess[1].close()
    assert torch.Tensor.backward is orig
    assert "loss" in ns.Run(sess[1].path).scalars

    # two threads, each with its own session: each run gets its own loss
    out = {}

    def worker(k, target):
        m = nn.Linear(4, 1)
        opt = torch.optim.SGD(m.parameters(), 0.0)
        with ns.inspect(m, opt, run=f"t{k}", runs_dir=tmp_path, verbose=False, analyze=False) as s:
            for _ in range(30):
                loss = (m(torch.zeros(2, 4)) * 0 + target).sum() / 2
                opt.zero_grad()
                loss.backward()
                opt.step()
            barrier.wait()  # both sessions close at the same moment
        out[k] = s.path

    barrier = threading.Barrier(2)
    ts = [threading.Thread(target=worker, args=(k, float(k + 1))) for k in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for k in range(2):
        _, loss = ns.Run(out[k]).scalar("loss")
        assert np.allclose(loss, k + 1), (k, loss[:5])
    assert torch.Tensor.backward is orig


def test_writer_drops_instead_of_growing(runs):
    m = mlp()
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    with ns.inspect(m, opt, run="drop", runs_dir=runs, verbose=False, analyze=False, flush_every=1) as s:
        s._writer.max_pending_bytes = 1  # a disk that can never keep up
        for i in range(20):
            loss = F.cross_entropy(m(X[:64]), Y[:64])
            opt.zero_grad()
            loss.backward()
            opt.step()
    meta = ns.Run(s.path).meta
    assert meta["dropped_records"]["batches"] > 0 and meta["status"] == "ok"


def _train(sess_kw, runs, steps=30):
    torch.manual_seed(0)
    m = mlp()
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    with ns.inspect(m, opt, runs_dir=runs, verbose=False, analyze=False, **sess_kw) as s:
        for i in range(steps):
            loss = F.cross_entropy(m(X[:64]), Y[:64])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return ns.open(s.path)


def test_profiles_set_cadence_and_explicit_args_win(runs):
    light = _train({"profile": "light", "run": "light"}, runs)
    assert light.meta["profile"] == "light"
    steps, _ = light.series(light.tensors_of_kind("grad")[0].id, "rms")
    assert list(steps) == [0, 10, 20]
    assert not light.tensors_of_kind("act_grad")  # light leaves activation gradients out
    upd = light.tensors_of_kind("update")
    assert upd and list(light.series(upd[0].id, "rms")[0]) == [0]  # update every 10 recording steps
    s_loss, _ = light.scalar("loss")
    assert len(s_loss) == 30  # the loss is recorded every step in every profile

    std = _train({"run": "std"}, runs)
    assert std.meta["profile"] == "standard" and std.tensors_of_kind("act_grad")
    assert len(std.series(std.tensors_of_kind("grad")[0].id, "rms")[0]) == 30

    mixed = _train({"profile": "light", "stats_every": 5, "run": "mixed"}, runs)
    assert list(mixed.series(mixed.tensors_of_kind("grad")[0].id, "rms")[0]) == [0, 5, 10, 15, 20, 25]
    with pytest.raises(ValueError):
        ns.Session(mlp(), None, profile="nope")


def test_exact_nonfinite_is_per_session(tmp_path):
    def run(name, exact):
        m = nn.Linear(4, 4)
        with torch.no_grad():
            m.weight[0, 0] = float("nan")  # 1 of 16 weights
        opt = torch.optim.SGD(m.parameters(), 0.0)
        return (
            m,
            opt,
            ns.Session(
                m, opt, run=name, runs_dir=tmp_path, verbose=False, analyze=False, exact_nonfinite=exact, weight_every=1
            ).start(),
        )

    a = run("exact", True)
    b = run("presence", False)  # started second: a global switch would override the first
    for m, opt, _ in (a, b):
        opt.zero_grad()
        m(torch.ones(2, 4)).sum().backward()
        opt.step()
    a[2].close()
    b[2].close()
    fa = ns.Run(a[2].path).series("weight", "frac_nonfinite", kind="weight")[1]
    fb = ns.Run(b[2].path).series("weight", "frac_nonfinite", kind="weight")[1]
    assert np.isclose(fa[0], 1 / 16) and fb[0] == 1.0
    assert ns.Run(a[2].path).meta["exact_nonfinite"] is True
