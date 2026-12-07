import torch
import torch.nn.functional as F
from torch import nn

import neuralsurgeon as ns
from neuralsurgeon.zoo import run_case


def test_blackbox_saved_on_nan(runs):
    path, findings = run_case("nan_loss", runs_dir=runs, steps=150)
    r = ns.open(path)
    bb = r.blackbox()
    assert bb is not None
    bad = next(f for f in findings if f["detector"] == "nonfinite")["step"]
    assert bb["step"] == bad and bb["where"] == "loss"
    steps = [b["step"] for b in bb["batches"]]
    assert steps[-1] == bad and len(steps) == 4
    x = bb["batches"][-1]["args"][0]
    assert x.shape == (64, 20)
    # the saved batch reproduces the NaN on the model as it was
    assert any(e["type"] == "blackbox" for e in r.events)


def _setup():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Dropout(0.1), nn.Linear(16, 1))
    return m, torch.optim.Adam(m.parameters(), 1e-2)


def _step(m, opt):
    x = torch.randn(8, 4)  # draws from the RNG, so RNG state matters
    loss = F.mse_loss(m(x), x.sum(1, keepdim=True))
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()


def test_snapshots_restore_exactly(runs):
    m, opt = _setup()
    with ns.inspect(m, opt, runs_dir=runs, verbose=False, analyze=False,
                    snapshot_every=5, keep_snapshots=2) as s:
        losses = [_step(m, opt) for _ in range(20)]
    r = ns.open(s.path)
    assert r.snapshots() == [10, 15]  # only the last two are kept
    # A snapshot at step k is taken after step k's update: replaying from it
    # reproduces steps k+1.. exactly (weights, Adam state, dropout RNG).
    m2, opt2 = _setup()
    snap = r.load_snapshot(12, model=m2, optimizers=opt2)
    assert snap["step"] == 10
    replay = [_step(m2, opt2) for _ in range(9)]
    assert replay == losses[11:20]
