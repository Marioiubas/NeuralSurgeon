"""The fourth request of the Chronos report, T14: findings of a part of the run."""

import json

import torch

import neuralsurgeon as ns
from neuralsurgeon import analysis


def test_t14_old_findings_do_not_speak_for_a_run_that_has_ended(tmp_path, monkeypatch):
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
    o = torch.optim.SGD(m.parameters(), lr=0.01)
    write = analysis.atomic_write

    def no_room(path, content):
        raise OSError(28, "No space left on device")

    with ns.inspect(m, o, run="r", runs_dir=tmp_path, flush_every=10, verbose=False) as s:
        for k in range(60):
            x = torch.randn(16, 4, generator=torch.Generator().manual_seed(k))
            o.zero_grad()
            loss = ((m(x) - x.sum(1, keepdim=True)) ** 2).mean()
            (loss * float("nan") if k == 45 else loss).backward()
            o.step()
            if k == 29:  # someone runs `neuralsurgeon analyze` on the live run
                s.flush()
                assert ns.analyze(tmp_path / "r") == []
        monkeypatch.setattr(analysis, "atomic_write", no_room)  # the disk fills up just before the end
    monkeypatch.setattr(analysis, "atomic_write", write)

    assert json.loads((tmp_path / "r" / "meta.json").read_text())["status"] == "ok"
    found = tmp_path / "r" / "findings.json"
    assert not found.exists() or json.loads(found.read_text()), (
        "status ok, and findings.json says that nothing is wrong"
    )
