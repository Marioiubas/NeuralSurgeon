import numpy as np
import pytest
import torch
import torch.nn.functional as F

import neuralsurgeon as ns
from neuralsurgeon import analysis
from neuralsurgeon import memory as M

# Activations are measured only where torch can say whether the user has saved-tensor
# hooks of their own (otherwise measuring could switch them off for a step).
measures_activations = pytest.mark.skipif(
    not hasattr(torch._C._autograd, "_top_saved_tensors_default_hooks"),
    reason=f"torch {torch.__version__} can't detect user saved-tensor hooks; activations aren't measured",
)


def _mlp():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4))


def _train(tmp_path, opt_cls=torch.optim.Adam, steps=3, micro=1, batch=32, **kw):
    m = _mlp()
    opt = opt_cls(m.parameters(), lr=1e-3)
    with ns.inspect(m, opt, runs_dir=tmp_path, run="mem", verbose=False, **kw) as s:
        for _ in range(steps):
            opt.zero_grad()
            for j in range(micro):
                b = batch * (j + 1)  # micro-batches of different sizes
                x, y = torch.randn(b, 8), torch.randint(0, 4, (b,))
                F.cross_entropy(m(x), y).backward()
            opt.step()
    return m, ns.open(s.path)


@measures_activations
def test_exact_bytes_for_a_small_mlp(tmp_path):
    m, r = _train(tmp_path, memory_every=1)
    n = sum(p.numel() for p in m.parameters())
    rep = M.report(r)
    assert rep["measured"] and rep["batch"] == 32
    assert rep["params"] == rep["grads"] == n * 4
    # Adam: exp_avg and exp_avg_sq per parameter, plus a scalar step tensor each
    assert n * 8 <= rep["optimizer"] <= n * 8 + 64 * len(list(m.parameters()))
    # saved for backward: the input (32x8) and the ReLU output (32x16, shared with
    # the second Linear's input); weights are excluded
    assert rep["activations"] == 32 * 8 * 4 + 32 * 16 * 4
    assert rep["per_sample"] == (8 + 16) * 4


@measures_activations
def test_grad_accumulation_keeps_the_largest_micro_batch(tmp_path):
    _, r = _train(tmp_path, opt_cls=torch.optim.SGD, micro=2, batch=16, memory_every=1)
    rep = M.report(r)
    assert rep["batch"] == 32
    assert rep["activations"] == 32 * (8 + 16) * 4
    assert rep["optimizer"] == 0


def test_memory_every_zero_records_nothing(tmp_path):
    _, r = _train(tmp_path, memory_every=0)
    assert not any(k.startswith("mem/") for k in r.scalars)
    assert not M.report(r)["measured"]


def test_user_saved_tensor_hooks_are_left_alone(tmp_path):
    m = _mlp()
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    packed = []

    def pack(t):
        packed.append(1)
        return t

    with ns.inspect(m, opt, runs_dir=tmp_path, run="mem", verbose=False, memory_every=1) as s:
        for _ in range(2):
            opt.zero_grad()
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                F.cross_entropy(m(torch.randn(4, 8)), torch.randint(0, 4, (4,))).backward()
            opt.step()
    assert packed  # the user's hooks still ran
    rep = M.report(ns.open(s.path))
    assert rep["measured"] and rep["activations"] is None and rep["params"] > 0


@measures_activations
def test_forecast_and_budget(tmp_path):
    _, r = _train(tmp_path, memory_every=1)
    rep = M.report(r, batch_sizes=[64, 100_000], budget="1MiB")
    per, static = rep["per_sample"], rep["static"]
    by = {f["batch"]: f for f in rep["forecast"]}
    assert set(by) == {32, 64, 100_000}
    assert by[64]["bytes"] == static + 64 * per
    assert by[64]["fits"] and not by[100_000]["fits"]
    assert rep["max_batch"] == int((2**20 - static) // per)
    text = M.format_report(rep)
    assert "DOES NOT FIT" in text and "largest batch" in text


def test_parse_and_format_bytes():
    assert M.parse_bytes("24GB") == 24 * 2**30  # GPU convention: GB means GiB
    assert M.parse_bytes("512MiB") == 512 * 2**20
    assert M.parse_bytes("1.5 KiB") == 1536
    assert M.parse_bytes(100) == 100
    with pytest.raises(ValueError):
        M.parse_bytes("lots")
    assert M.fmt_bytes(1536) == "1.5 KiB"


def test_memory_pressure_detector(tmp_path):
    _, r = _train(tmp_path, memory_every=1)
    assert analysis._memory_pressure(r) is None  # CPU run: no peak recorded
    steps = r.scalars["mem/params"][0]

    r.scalars["mem/peak"] = (steps, np.full(len(steps), 9.5e9))
    r.scalars["mem/device_total"] = (steps, np.full(len(steps), 10e9))
    f = analysis._memory_pressure(r)
    assert f is not None and f.severity == "warning" and "95%" in f.title
    r.scalars["mem/peak"] = (steps, np.full(len(steps), 5e9))
    assert analysis._memory_pressure(r) is None


@measures_activations
def test_cli_memory(tmp_path, capsys):
    from neuralsurgeon.cli import main

    _, r = _train(tmp_path, memory_every=1)
    assert main(["memory", str(r.path), "--batch", "128", "--budget", "1GB"]) == 0
    out = capsys.readouterr().out
    assert "batch    128" in out and "fits" in out


def test_zero_counts_only_where_shown(tmp_path):
    # frac_zero costs a count_nonzero per tensor; only activations and parameter gradients show it
    _, r = _train(tmp_path, memory_every=0)
    assert np.isfinite(r.series("0.weight", "frac_zero", kind="grad")[1]).all()
    assert np.isnan(r.series("0.weight", "frac_zero", kind="weight")[1]).all()
    assert np.isfinite(r.series("0.weight", "rms", kind="weight")[1]).all()
