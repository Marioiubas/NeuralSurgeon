"""Snapshots of runs with frozen parameters: the base is written once and verified."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import neuralsurgeon as ns
from neuralsurgeon.diff import load_state
from neuralsurgeon.store import FROZEN_BASE, SnapshotIntegrityError, atomic_save, safe_load


class Adapted(nn.Module):
    """A large frozen 'base' with a small trainable adapter, as in LoRA."""

    def __init__(self):
        super().__init__()
        self.base = nn.Linear(256, 256)
        self.down = nn.Linear(256, 4, bias=False)  # rank-4 adapter
        self.up = nn.Linear(4, 256, bias=False)
        nn.init.zeros_(self.up.weight)
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


def _setup():
    torch.manual_seed(0)
    model = Adapted()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    g = torch.Generator().manual_seed(1)
    xs, ys = torch.randn(16, 8, 256, generator=g), torch.randn(16, 8, 256, generator=g)

    def batch_at(step):
        return xs[step % 16], ys[step % 16]

    def train_step(m, o, batch):
        x, y = batch
        loss = F.mse_loss(m(x), y)
        o.zero_grad()
        loss.backward()
        o.step()
        return loss

    return model, opt, train_step, batch_at


def _record(runs, steps=12, **kw):
    model, opt, train_step, batch_at = _setup()
    losses = {}
    with ns.inspect(model, opt, run="lora", runs_dir=runs, snapshot_every=3, keep_snapshots=10, verbose=False,
                    analyze=False, **kw) as s:  # fmt: skip
        for i in range(steps):
            losses[i] = train_step(model, opt, batch_at(i)).item()
    return s.path, losses, model, opt, train_step, batch_at


def test_frozen_base_is_written_once_and_referenced(runs):
    path, losses, model, opt, train_step, batch_at = _record(runs)
    snaps = path / "snapshots"
    base = safe_load(snaps / FROZEN_BASE)
    assert set(base["tensors"]) == {"base.weight", "base.bias"}
    for f in sorted(snaps.glob("step-*.pt")):
        snap = safe_load(f)
        assert set(snap["model"]) == {"down.weight", "up.weight"}  # the frozen base is not repeated
        assert set(snap["frozen_base"]["digests"]) == {"base.weight", "base.bias"}
    # full state comes back, identical to the model's
    full = ns.Run(path).snapshot_model_state()
    assert set(full) == set(model.state_dict())
    assert torch.equal(full["base.weight"], model.base.weight)
    # and replay from a snapshot is still exact
    rp = ns.Replay(path, model, opt, train_step, batch_at)
    start = rp.snapshots[1] + 1
    r = rp.run(start, start + 2, record=False)
    assert all(r.losses[k] == losses[k] for k in r.losses)


def test_snapshot_files_are_much_smaller_than_full_ones(runs):
    lean, *_ = _record(runs)
    full, *_ = _record(runs / "full", snapshot_frozen="every")
    assert not (full / "snapshots" / FROZEN_BASE).exists()
    size = lambda p: sum(f.stat().st_size for f in (p / "snapshots").glob("step-*.pt"))  # noqa: E731
    assert size(lean) < 0.3 * size(full)  # base 65,792 values vs adapter 2,048 (+ Adam state)
    assert set(safe_load(next((full / "snapshots").glob("step-*.pt")))["model"]) == set(_setup()[0].state_dict())


def test_tampered_base_is_refused(runs):
    path, *_ = _record(runs)
    f = path / "snapshots" / FROZEN_BASE
    base = safe_load(f)
    base["tensors"]["base.weight"] = base["tensors"]["base.weight"] + 1e-3
    atomic_save(base, f)
    with pytest.raises(SnapshotIntegrityError, match="digests"):
        ns.Run(path).snapshot_model_state()
    f.unlink()
    with pytest.raises(SnapshotIntegrityError, match="missing"):
        ns.Run(path).snapshot_model_state()


def test_edited_frozen_weight_is_kept_in_full(runs):
    model, opt, train_step, batch_at = _setup()
    original = model.base.weight.detach().clone()
    with ns.inspect(model, opt, run="edit", runs_dir=runs, snapshot_every=2, keep_snapshots=10, verbose=False,
                    analyze=False) as s:  # fmt: skip
        for i in range(8):
            if i == 4:
                with torch.no_grad():
                    model.base.weight.mul_(0.5)  # an in-place weight edit of a frozen tensor
            train_step(model, opt, batch_at(i))
    run = ns.Run(s.path)
    early = run.snapshot_model_state(2)
    late = run.snapshot_model_state(6)
    assert torch.equal(early["base.weight"], original)
    assert torch.equal(late["base.weight"], original * 0.5)
    assert "base.weight" in safe_load(run.snapshot_path(6))["model"]  # stored, not referenced
    assert "base.bias" not in safe_load(run.snapshot_path(6))["model"]
    # restoring the early snapshot puts the unedited weight back
    run.load_snapshot(2, model=model)
    assert torch.equal(model.base.weight, original)


def test_checkpoint_diff_reads_lean_snapshots(runs):
    path, *_ = _record(runs)
    a = load_state(f"{path}@3")
    b = load_state(str(path / "snapshots" / "step-0000009.pt"))
    assert set(a) == set(b) == {"base.weight", "base.bias", "down.weight", "up.weight"}
    assert torch.equal(a["base.weight"], b["base.weight"])
    assert not torch.equal(a["up.weight"], b["up.weight"])


def test_bad_option_rejected():
    with pytest.raises(ValueError, match="snapshot_frozen"):
        ns.Session(nn.Linear(2, 2), None, snapshot_frozen="sometimes", verbose=False)
