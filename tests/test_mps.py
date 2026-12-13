"""Apple Silicon (MPS). Skipped elsewhere; run on a Mac to cover what CI cannot."""

from __future__ import annotations

import pytest
import torch
from torch import nn

import neuralsurgeon as ns
from neuralsurgeon.recorder import _scalars_to_host

mps = pytest.mark.skipif(
    not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()), reason="needs Apple Silicon (MPS)"
)


def test_scalars_to_host_keeps_integers_exact():
    big = 2**53 + 1  # not representable as float64 or float32
    out = _scalars_to_host({"a": torch.tensor(big), "b": torch.tensor(0.25), "c": 3})
    assert out == {"a": float(big), "b": 0.25, "c": 3.0}
    assert int(torch.tensor(big).item()) == big


@mps
def test_recording_with_labels_on_mps(tmp_path):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Embedding(50, 16), nn.Linear(16, 50)).to("mps")
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    with ns.inspect(model, optimizer=opt, runs_dir=tmp_path, profile="full", verbose=False) as s:
        for _ in range(12):
            x = torch.randint(0, 50, (8, 10), device="mps")
            y = x.roll(-1, 1)
            y[:, -1] = -100
            s.log_labels(y, x)
            loss = nn.functional.cross_entropy(model(x).reshape(-1, 50), y.reshape(-1), ignore_index=-100)
            loss.backward()
            opt.step()
            opt.zero_grad()
        path = s.path
    run = ns.Run(path)
    steps, values = run.scalar("labels/top_share")
    assert len(steps) > 0 and ((values >= 0) & (values <= 1)).all()
    assert run.num_steps >= 12


@mps
def test_lora_on_mps(tmp_path, monkeypatch):
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    monkeypatch.setenv("NEURALSURGEON_HOME", str(tmp_path / "home"))
    from test_tune import _tiny_model
    from test_tune_lora import _rows

    base = ns.tune.load_base(_tiny_model(tmp_path / "m", n_embd=64, n_layer=2, n_head=4))
    res = ns.tune.lora(base, _rows(64), runs_dir=tmp_path / "runs", device="mps", max_steps=8, batch_size=8)
    assert res.steps == 8 and res.stopped_reason is None
    assert res.memory["estimate"]["device"] == "mps"
    assert res.memory["estimate"]["available"]
    model, _, _ = ns.tune.adapters.load(res.adapter_id, force=True)
    assert model is not None


def test_mps_estimate_includes_allocator_cache(monkeypatch):
    from neuralsurgeon.tune import memcheck

    monkeypatch.setattr(memcheck, "device_memory", lambda d: (8 << 30, 16 << 30))
    model = nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 8))
    model[0].weight.requires_grad_(False)
    cpu = memcheck.estimate_training(model, batch_size=2, seq_len=8, device="cpu")
    mps_est = memcheck.estimate_training(model, batch_size=2, seq_len=8, device="mps")
    assert cpu.cache == 0
    assert mps_est.cache == int(1.25 * (1 << 30))
    assert mps_est.total == cpu.total + mps_est.cache
    assert "allocator cache (MPS)" in mps_est.format()
