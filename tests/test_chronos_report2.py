"""The test of the second report of the Chronos session (T10), as it was sent."""

import warnings

import torch
import torch.nn.functional as F

import neuralsurgeon as ns


def setup():
    torch.manual_seed(1)
    m = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU(), torch.nn.Linear(64, 4))
    return m, [torch.optim.AdamW(m[0].parameters(), lr=1e-3), torch.optim.SGD(m[2].parameters(), lr=1e-2)]


def train(m, opts, first, stop):
    for k in range(first, stop):
        x = torch.randn(32, 16, generator=torch.Generator().manual_seed(1000 + k))
        loss = F.cross_entropy(m(x), (x[:, 0] > 0).long())
        for o in opts:
            o.zero_grad()
        loss.backward()
        for o in opts:
            o.step()


def test_t10_resuming_with_two_optimizers_is_exact_or_says_that_it_is_not(tmp_path):
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        m, opts = setup()
        with ns.inspect(m, opts, run="r", runs_dir=tmp_path, snapshot_every=5, keep_snapshots=99, verbose=False):
            train(m, opts, 0, 20)
        want = [p.clone() for p in m.parameters()]
        m, opts = setup()
        ns.open(tmp_path / "r").load_snapshot(10, model=m, optimizers=opts)
        train(m, opts, 11, 20)
    exact = all(torch.equal(a, b) for a, b in zip(m.parameters(), want))
    assert exact or any("optimizer" in str(w.message) for w in told)
