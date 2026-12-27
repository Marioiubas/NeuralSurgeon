"""The fifth request of the Chronos report, T15: a run that ends while an analysis of it is being written."""

import json

import torch

import neuralsurgeon as ns
from neuralsurgeon import analysis


def test_t15_the_run_ends_while_an_analysis_is_being_written(tmp_path, monkeypatch):
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
    o = torch.optim.SGD(m.parameters(), lr=0.01)
    s = ns.Session(m, o, run="r", runs_dir=tmp_path, flush_every=10, verbose=False).start()

    def train(first, stop):
        for k in range(first, stop):
            x = torch.randn(16, 4, generator=torch.Generator().manual_seed(k))
            o.zero_grad()
            loss = ((m(x) - x.sum(1, keepdim=True)) ** 2).mean()
            (loss * float("nan") if k == 45 else loss).backward()
            o.step()

    train(0, 30)
    s.flush()
    write = analysis.atomic_write

    def late(path, content):  # the analysis has looked at meta.json for the last time; now the run goes on and ends
        monkeypatch.setattr(analysis, "atomic_write", write)
        train(30, 60)
        s.close()
        write(path, content)

    monkeypatch.setattr(analysis, "atomic_write", late)
    ns.analyze(tmp_path / "r")  # someone else's, on the live run
    if analysis.atomic_write is late:  # it does not write for a live run
        monkeypatch.setattr(analysis, "atomic_write", write)
        train(30, 60)
        s.close()

    assert json.loads((tmp_path / "r" / "meta.json").read_text())["status"] == "ok"
    found = tmp_path / "r" / "findings.json"
    assert not found.exists() or "nonfinite" in found.read_text(), "status ok, and findings.json leaves out the NaN"
