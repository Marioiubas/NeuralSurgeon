import json

import numpy as np
import pytest
import torch
from torch import nn

import neuralsurgeon as ns
from neuralsurgeon import _stats as S


def _finalize_one(x):
    raw = S.raw(x).numpy()[None]
    return dict(zip(S.STAT_NAMES, S.finalize(raw, np.array([x.numel()]))[0]))


def test_stats_match_numpy():
    x = torch.tensor([[0.0, 1.0, -2.0], [3.0, 0.0, -4.0]])
    st = _finalize_one(x)
    a = x.numpy()
    assert st["mean"] == pytest.approx(a.mean())
    assert st["rms"] == pytest.approx(np.sqrt((a**2).mean()))
    assert st["std"] == pytest.approx(a.std(), rel=1e-5)
    assert st["absmax"] == pytest.approx(4.0)
    assert st["frac_zero"] == pytest.approx(2 / 6)
    assert st["frac_nonfinite"] == 0


@pytest.mark.parametrize("exact", [False, True])
def test_nonfinite_detected(exact):
    S.EXACT_NONFINITE = exact
    try:
        x = torch.tensor([1.0, float("nan"), 2.0, float("inf")])
        st = _finalize_one(x)
        assert st["frac_nonfinite"] == (0.5 if exact else 1.0)
        assert np.isnan(st["rms"])  # meaningless once NaN is in the tensor
    finally:
        S.EXACT_NONFINITE = False


def test_micro_batches_combine_exactly():
    a, b = torch.randn(10), torch.randn(30) * 3
    raws = torch.stack([S.raw(a), S.raw(b)]).numpy()
    ids, comb, n = S.combine(np.array([7, 7]), raws, np.array([10.0, 30.0]))
    st = dict(zip(S.STAT_NAMES, S.finalize(comb, n)[0]))
    both = torch.cat([a, b])
    assert st["rms"] == pytest.approx(both.pow(2).mean().sqrt().item(), rel=1e-5)
    assert st["absmax"] == pytest.approx(both.abs().max().item())


def _train(model, opt, steps, accum=1):
    torch.manual_seed(1)
    for _ in range(steps):
        opt.zero_grad()
        for _ in range(accum):
            loss = model(torch.randn(8, 4)).pow(2).mean()
            ns.log(loss=loss)
            loss.backward()
        opt.step()


def test_run_roundtrip(runs):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    with ns.inspect(m, opt, run="rt", runs_dir=runs, verbose=False, weight_every=2, hist_every=5) as s:
        _train(m, opt, 12, accum=3)
    r = ns.open(s.path)
    assert r.num_steps == 12
    kinds = {t.kind for t in r.tensors}
    assert {"act", "act_grad", "grad", "weight", "update", "opt"} <= kinds
    steps, loss = r.scalar("loss")
    assert len(loss) == 12 and np.isfinite(loss).all()
    steps, gn = r.scalar("grad_norm")
    assert len(gn) == 12
    # act stats: 3 micro-batches folded into one row per step
    s_, rms = r.series("1", "rms")
    assert len(s_) == 12
    # weight recorded every 2 steps
    ws, _ = r.series("0.weight", "rms", kind="weight")
    assert list(ws) == list(range(0, 12, 2))
    h = r.hist("0", step=10)
    assert h["steps"] == [10] and len(h["counts"][0]) == S.HIST_BINS
    meta = json.loads((s.path / "meta.json").read_text())
    assert meta["status"] == "ok" and meta["steps"] == 12
    assert (s.path / "findings.json").exists()


def test_execution_order(runs):
    m = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    opt = torch.optim.SGD(m.parameters(), 0.01)
    with ns.inspect(m, opt, runs_dir=runs, verbose=False, analyze=False) as s:
        _train(m, opt, 2)
    r = ns.open(s.path)
    acts = [t.name for t in r.tensors_of_kind("act")]
    assert acts == ["<input>", "0", "1", "2", "<output>"]
    assert r.tensor("2.weight").order == r.tensor("2").order > r.tensor("0").order


def test_optimizer_found_automatically(runs):
    m = nn.Linear(4, 1)
    opt = torch.optim.SGD(m.parameters(), 0.01)
    with ns.inspect(m, runs_dir=runs, verbose=False, analyze=False) as s:
        _train(m, opt, 5)
    assert s.step_idx == 5


def test_other_optimizers_ignored(runs):
    m, other = nn.Linear(4, 1), nn.Linear(4, 1)
    opt = torch.optim.SGD(m.parameters(), 0.01)
    opt2 = torch.optim.SGD(other.parameters(), 0.01)
    with ns.inspect(m, runs_dir=runs, verbose=False, analyze=False) as s:
        for _ in range(3):
            other(torch.randn(2, 4)).sum().backward()
            opt2.step()
        _train(m, opt, 4)
    assert s.step_idx == 4


def test_manual_steps_for_inference(runs):
    m = nn.Sequential(nn.Linear(4, 4), nn.Tanh())
    with ns.inspect(m, runs_dir=runs, verbose=False, analyze=False) as s, torch.no_grad():
        for _ in range(3):
            m(torch.randn(2, 4))
            ns.step()
    r = ns.open(s.path)
    assert r.num_steps == 3
    assert [t.name for t in r.tensors_of_kind("act")] == ["<input>", "0", "1", "<output>"]


def test_stats_every(runs):
    m = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 1))
    opt = torch.optim.SGD(m.parameters(), 0.01)
    with ns.inspect(m, opt, runs_dir=runs, verbose=False, analyze=False, stats_every=3) as s:
        _train(m, opt, 9)
    r = ns.open(s.path)
    steps, _ = r.series("0", "rms")
    assert list(steps) == [0, 3, 6]
    assert len(r.scalar("loss")[1]) == 9  # scalars every step


def test_halt_on_nonfinite(runs):
    class Bad(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(2, 2)
            self.n = 0

        def forward(self, x):
            self.n += 1
            y = self.lin(x)
            return torch.log(y - 1e9) if self.n > 2 else y

    m = Bad()
    opt = torch.optim.SGD(m.parameters(), 0.01)
    with pytest.raises(ns.NonFiniteError), ns.inspect(m, opt, runs_dir=runs, verbose=False, halt_on_nonfinite=True):
        for _ in range(5):
            opt.zero_grad()
            m(torch.randn(3, 2)).sum().backward()
            opt.step()


def test_exception_still_writes_run(runs):
    orig = torch.Tensor.backward
    m = nn.Linear(4, 1)
    opt = torch.optim.SGD(m.parameters(), 0.01)
    with pytest.raises(ValueError), ns.inspect(m, opt, run="boom", runs_dir=runs, verbose=False) as s:
        _train(m, opt, 3)
        raise ValueError("user code failed")
    meta = json.loads((s.path / "meta.json").read_text())
    assert meta["status"] == "error" and "user code failed" in meta["error"]
    assert ns.open(s.path).num_steps == 3
    assert torch.Tensor.backward is orig  # the patch is undone even when user code raises


def test_custom_detector(runs):
    @ns.detector(severity="info")
    def always_on(run):
        return f"saw {run.num_steps} steps"

    try:
        m = nn.Linear(2, 1)
        opt = torch.optim.SGD(m.parameters(), 0.01)
        with ns.inspect(m, opt, runs_dir=runs, verbose=False) as s:
            for _ in range(4):
                opt.zero_grad()
                m(torch.randn(3, 2)).sum().backward()
                opt.step()
        titles = [f["title"] for f in ns.open(s.path).findings()]
        assert "saw 4 steps" in titles
    finally:
        ns.analysis._REGISTRY.pop("always_on")


def test_channel_dim_follows_producing_layer():
    from neuralsurgeon import _stats as St

    relu = nn.ReLU()
    x4, x3, x2 = torch.zeros(2, 5, 6, 7), torch.zeros(2, 5, 6), torch.zeros(2, 5)
    assert St.channel_dim_for(relu, x4, St.layout_of(nn.Conv2d(3, 5, 1))) == 1
    assert St.channel_dim_for(relu, x3, St.layout_of(nn.Conv1d(3, 5, 1))) == 1  # (N, C, L)
    assert St.channel_dim_for(relu, x3, St.layout_of(nn.Linear(4, 6))) == -1  # (B, T, D)
    assert St.channel_dim_for(relu, x4, None) == 1  # unknown producer: image-like
    assert St.channel_dim_for(relu, x3, None) == -1
    assert St.channel_dim_for(relu, x2, "first") == -1  # (N, C): features are last anyway
    assert St.channel_dim_for(nn.BatchNorm2d(5), x4, "last") == 1  # the module's own layout wins
    assert St.layout_of(nn.Dropout()) is None  # layout-preserving


def test_dead_units_after_conv_dropout_relu(tmp_path):
    # Conv1d -> Dropout -> ReLU: the dropout must not hide the conv's layout
    torch.manual_seed(0)
    m = nn.Sequential(nn.Conv1d(2, 8, 3, padding=1), nn.Dropout(0.0), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 16, 2))
    with torch.no_grad():
        m[0].bias[:6].fill_(-50.0)
    opt = torch.optim.SGD(m.parameters(), lr=0.0)
    with ns.inspect(m, opt, runs_dir=tmp_path, verbose=False, analyze=False) as s:
        for _ in range(2):
            opt.zero_grad()
            m(torch.randn(4, 2, 16)).sum().backward()
            opt.step()
    _, d = ns.Run(s.path).series("2", "dead_frac", kind="act")
    assert abs(float(d[-1]) - 6 / 8) < 1e-6


def test_session_control_api(runs):
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with ns.inspect(model, opt, run="ctl", runs_dir=runs, verbose=False, analyze=False, stats_every=5) as s:
        hist = s.hist_every
        prev = s.set_cadence(stats_every=1, hist_every=2)
        assert prev == {"stats_every": 5, "hist_every": hist}
        assert (s.stats_every, s.hist_every) == (1, 2)
        with pytest.raises(ValueError):
            s.set_cadence(bogus_every=1)
        with pytest.raises(ValueError):
            s.set_cadence(stats_every=0)
        s.restore_cadence(prev)
        assert s.stats_every == 5
        model(torch.randn(3, 4)).sum().backward()
        opt.step()
        s.emit_event(None, "note", text="hello")
        s.flush()
    s.emit_event(0, "late")  # after close: ignored, no error
    s.flush()
    ev = [e for e in ns.Run(s.path).events if e["type"] in ("note", "late")]
    assert ev == [{**ev[0], "type": "note", "text": "hello", "step": 1}]


@pytest.mark.parametrize("with_update", [True, False])
def test_update_copies_only_when_captured(runs, with_update):
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    capture = ("act", "grad", "weight", "update") if with_update else ("act", "grad", "weight")
    held = []
    with ns.inspect(model, opt, runs_dir=runs, verbose=False, analyze=False, capture=capture, update_every=1) as s:
        h = opt.register_step_pre_hook(lambda o, a, k: held.append(len(s._prev_params)))
        for _ in range(3):
            opt.zero_grad()
            model(torch.randn(5, 4)).sum().backward()
            opt.step()
        h.remove()
    assert held == ([4] * 3 if with_update else [0] * 3)
    assert not s._prev_params  # freed after each step
