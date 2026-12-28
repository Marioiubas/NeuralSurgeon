"""The sixth request of the Chronos report, T17: an analysis while a run is being closed."""

import json

import torch

import neuralsurgeon as ns


def test_t17_an_analysis_during_the_end_of_a_run_leaves_nothing_beside_ok(tmp_path, monkeypatch):
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
    o = torch.optim.SGD(m.parameters(), lr=0.01)
    s = ns.Session(m, o, run="r", runs_dir=tmp_path, flush_every=10, verbose=False).start()
    path, seen = tmp_path / "r", []
    write_json = s._writer.write_json

    def write(name, data):
        last = name == "meta.json" and data["status"] == "ok"
        if last:
            ns.analyze(path)  # by someone else, just before the last meta.json
        write_json(name, data)
        if last:  # what a reader finds now, and for good if the run is killed here
            seen.append((json.loads((path / "meta.json").read_text())["status"], (path / "findings.json").exists()))

    monkeypatch.setattr(s._writer, "write_json", write)
    for k in range(30):
        x = torch.randn(16, 4, generator=torch.Generator().manual_seed(k))
        o.zero_grad()
        ((m(x) - x.sum(1, keepdim=True)) ** 2).mean().backward()
        o.step()
    s.close()
    assert seen == [("ok", False)]
