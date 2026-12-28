"""The sixth request of the Chronos report, T18 and T19: early errors, and the command line."""

import json
import warnings

import pytest
import torch

import neuralsurgeon as ns
from neuralsurgeon import cli


def make():
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
    return m, torch.optim.SGD(m.parameters(), lr=0.1)


def step(m, o, k, bad=False):
    x = torch.randn(16, 4, generator=torch.Generator().manual_seed(k))
    o.zero_grad()
    loss = ((m(x) - x.sum(1, keepdim=True)) ** 2).mean()
    (loss * float("nan") if bad else loss).backward()
    o.step()


@pytest.mark.parametrize("last", [0, 1, 5])
def test_t18_an_error_after_another_forward_pass_is_exact_or_warns(tmp_path, last):
    m, o = make()
    s = torch.optim.lr_scheduler.CosineAnnealingLR(o, 30)
    with (
        pytest.raises(RuntimeError),
        ns.inspect(m, o, run="r", runs_dir=tmp_path, snapshot_every=1, verbose=False, state={"s": s}),
    ):
        for k in range(10):
            step(m, o, k)
            if k == last:
                m(torch.zeros(1, 4))  # a prediction, say, in which the user's own code fails
                raise RuntimeError
            s.step()
    m, o = make()
    s = torch.optim.lr_scheduler.CosineAnnealingLR(o, 30)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        ns.open(tmp_path / "r").load_snapshot(model=m, optimizers=o, state={"s": s})
    assert s.last_epoch == last + 1 or said


def test_t19_the_command_line_does_not_pass_a_run_that_ended_meanwhile(tmp_path, monkeypatch, capsys):
    m, o = make()
    s = ns.Session(m, o, run="r", runs_dir=tmp_path, flush_every=10, verbose=False).start()
    for k in range(20):
        step(m, o, k)
    analyze = cli.analyze

    def and_then_it_ends(path, *a, **kw):
        findings = analyze(path, *a, **kw)
        if not s._closed:
            step(m, o, 20, bad=True)
            s.close()
        return findings

    monkeypatch.setattr(cli, "analyze", and_then_it_ends)
    code = cli.main(["analyze", str(tmp_path / "r"), "--fail-on", "error"])
    assert json.loads((tmp_path / "r" / "meta.json").read_text())["status"] == "ok"
    assert code == 1 and "no problems found" not in capsys.readouterr().out
