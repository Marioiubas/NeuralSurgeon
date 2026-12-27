"""The third request of the Chronos report, T12: gradients left over when the run is killed."""

import shutil
import warnings

import torch

import neuralsurgeon as ns

N = 12


def setup():
    torch.manual_seed(1)
    m = torch.nn.ModuleDict({"d": torch.nn.Linear(8, 1), "g": torch.nn.Linear(4, 8)})
    return m, torch.optim.AdamW(m["d"].parameters(), lr=1e-2), torch.optim.AdamW(m["g"].parameters(), lr=1e-2)


def train(m, d, g, first, stop, after=lambda k: None):
    """A GAN that clears the gradients after each step: the generator's backward pass leaves some in d."""
    for k in range(first, stop):
        r = torch.Generator().manual_seed(1000 + k)
        real, z = torch.randn(16, 8, generator=r) + 1, torch.randn(16, 4, generator=r)
        (m["d"](m["g"](z).detach()).sigmoid().mean() - m["d"](real).sigmoid().mean()).backward()
        d.step()
        d.zero_grad()
        (-m["d"](m["g"](z)).sigmoid().mean()).backward()
        g.step()
        g.zero_grad()
        after(k)


def test_t12_gradients_missing_after_a_kill_are_told(tmp_path):
    m, d, g = setup()
    with ns.inspect(m, [d, g], run="r", runs_dir=tmp_path, snapshot_every=1, keep_snapshots=99, verbose=False) as s:
        s._write_live_meta()
        # what a kill at the end of iteration k leaves on the disk
        train(m, d, g, 0, N, after=lambda k: shutil.copytree(tmp_path / "r", tmp_path / f"killed-{k}"))
    want = [p.clone() for p in m.parameters()]
    silent = []
    for k in range(1, N - 1):  # after iteration 0 there is no snapshot yet
        m, d, g = setup()
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            snap = ns.open(tmp_path / f"killed-{k}").load_snapshot(k, model=m, optimizers=[d, g])["step"]
        train(m, d, g, snap + 1, N)
        exact = all(torch.equal(a, b) for a, b in zip(m.parameters(), want))
        if not exact and not told:
            silent.append(k)
    assert silent == []
