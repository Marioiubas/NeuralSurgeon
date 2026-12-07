import math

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
        return x[j:j + 64], y[j:j + 64]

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
    with ns.inspect(model, opt, run="explode", runs_dir=runs, snapshot_every=3, keep_snapshots=100,
                    verbose=False, analyze=False) as s:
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
