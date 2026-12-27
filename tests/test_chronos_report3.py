"""The third request of the Chronos report, T11: gradients that a generator adds up over several iterations."""

import warnings

import torch

import neuralsurgeon as ns

N = 24


def setup():
    torch.manual_seed(1)
    m = torch.nn.ModuleDict({"d": torch.nn.Linear(8, 1), "g": torch.nn.Linear(4, 8)})
    return m, torch.optim.AdamW(m["d"].parameters(), lr=1e-2), torch.optim.AdamW(m["g"].parameters(), lr=1e-2)


def train(m, d, g, first, stop, every=4):
    """A GAN. The discriminator steps in each iteration; the generator adds up the gradients of `every` iterations."""
    for k in range(first, stop):
        r = torch.Generator().manual_seed(1000 + k)
        real, z = torch.randn(16, 8, generator=r) + 1, torch.randn(16, 4, generator=r)
        d.zero_grad()
        (m["d"](m["g"](z).detach()).sigmoid().mean() - m["d"](real).sigmoid().mean()).backward()
        d.step()
        (-m["d"](m["g"](z)).sigmoid().mean()).backward()
        if k % every == every - 1:
            g.step()
            g.zero_grad()


def test_t11_a_generator_that_accumulates_is_exact_or_told(tmp_path):
    m, d, g = setup()
    with ns.inspect(m, [d, g], run="r", runs_dir=tmp_path, snapshot_every=1, keep_snapshots=99, verbose=False):
        train(m, d, g, 0, N)
    want = [p.clone() for p in m.parameters()]
    silent = []
    for snap in range(N):
        m, d, g = setup()
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            ns.open(tmp_path / "r").load_snapshot(snap, model=m, optimizers=[d, g])
        train(m, d, g, snap + 1, N)
        exact = all(torch.equal(a, b) for a, b in zip(m.parameters(), want))
        if not exact and not any("optimizer" in str(w.message) for w in told):
            silent.append(snap)
    assert silent == []
