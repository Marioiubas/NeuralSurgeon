"""The fourth request of the Chronos report, T13: resuming a run that ended early, with a scheduler."""

import json
import warnings

import pytest
import torch
import torch.nn.functional as F

import neuralsurgeon as ns

L = torch.optim.lr_scheduler
SCHEDULERS = {
    "none": None,
    "cosine": lambda o: L.CosineAnnealingLR(o, 30),
    "warmup": lambda o: L.LambdaLR(o, lambda s: min(1.0, (s + 1) / 20)),
    "step": lambda o: L.StepLR(o, 5, 0.5),
}
STEPS = 20


def setup(kind):
    torch.manual_seed(1)
    m = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 4))
    o = torch.optim.AdamW(m.parameters(), lr=1e-2)
    return m, o, SCHEDULERS[kind](o) if SCHEDULERS[kind] else None


def train(m, o, s, first, between=None):
    for k in range(first, STEPS):
        x = torch.randn(32, 16, generator=torch.Generator().manual_seed(1000 + k))
        o.zero_grad()
        F.cross_entropy(m(x), (x[:, 0] > 0).long()).backward()
        o.step()
        if between:
            between(k)
        if s:
            s.step()


def ends_early(tmp_path, kind, how, last):
    """Trains until the step `last`, and leaves the block there."""
    m, o, s = setup(kind)
    kw = {"max_steps": last + 1} if how == "max_steps" else {}
    if s:
        kw["state"] = {"s": s}

    session = None

    def between(k):
        if how == "error" and k == last:
            raise RuntimeError("the user's own code fails here")
        if how == "stop" and k == last - 1:
            session.surgeon.submit({"op": "stop"})  # taken after the next step

    try:
        with ns.inspect(
            m, o, run="r", runs_dir=tmp_path, snapshot_every=1, keep_snapshots=99, verbose=False, **kw
        ) as session:
            train(m, o, s, 0, between)
    except RuntimeError:
        assert how == "error"
    meta = json.loads((tmp_path / "r" / "meta.json").read_text())
    assert meta["steps"] == last + 1, "it did not end where it should"


@pytest.mark.parametrize("how", ["max_steps", "stop", "error"])
@pytest.mark.parametrize("kind", SCHEDULERS)
def test_t13_resuming_a_run_that_ended_early_is_exact_or_warns(tmp_path, kind, how):
    m, o, s = setup(kind)
    train(m, o, s, 0)
    want = [p.clone() for p in m.parameters()]
    silent = []
    for last in range(2, 18):
        d = tmp_path / str(last)
        ends_early(d, kind, how, last)
        m, o, s = setup(kind)
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            snap = ns.open(d / "r").load_snapshot(model=m, optimizers=o, **({"state": {"s": s}} if s else {}))
        train(m, o, s, snap["step"] + 1)
        exact = all(torch.equal(a, b) for a, b in zip(want, m.parameters()))
        if not exact and not said:
            silent.append(last)
    assert not silent, f"wrong and not said after {len(silent)} of 16 ends: {silent}"
