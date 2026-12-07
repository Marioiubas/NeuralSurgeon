import copy
import json

import torch
import torch.nn.functional as F

import neuralsurgeon as ns
from neuralsurgeon.cli import main
from neuralsurgeon.diff import linear_cka
from neuralsurgeon.zoo import _data, mlp


def test_cka_invariances():
    torch.manual_seed(0)
    x = torch.randn(200, 16)
    q, _ = torch.linalg.qr(torch.randn(16, 16))
    assert abs(linear_cka(x, 3 * x @ q) - 1) < 1e-6
    assert linear_cka(x, torch.randn(200, 16)) < 0.3
    wide = torch.randn(20, 100)  # Gram path
    assert abs(linear_cka(wide, 2 * wide) - 1) < 1e-6


def test_diff_training_and_low_rank(tmp_path):
    x, y = _data(n=2048)
    torch.manual_seed(0)
    m = mlp()
    a = copy.deepcopy(m)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for i in range(150):
        j = (i % 24) * 64
        loss = F.cross_entropy(m(x[j : j + 64]), y[j : j + 64])
        opt.zero_grad()
        loss.backward()
        opt.step()
    probe = [(x[1536 + k : 1664 + k], y[1536 + k : 1664 + k]) for k in range(0, 512, 128)]
    rep = ns.diff(a, m, model=mlp(), probe=probe)
    assert rep.behaviour["accuracy_b"] > rep.behaviour["accuracy_a"]
    assert rep.behaviour["fixed"] > rep.behaviour["broke"]
    assert all(l.cka is None or 0 <= l.cka <= 1 + 1e-6 for l in rep.layers)
    assert rep.most_changed(1)[0].rel_change > 0
    json.dumps(rep.to_dict())

    # rank-1 edit is flagged as a low-rank update; files work as inputs
    b = {k: v.clone() for k, v in m.state_dict().items()}
    b["2.weight"] += 0.05 * torch.randn(64, 1) @ torch.randn(1, 64)
    pa, pb = tmp_path / "a.pt", tmp_path / "b.pt"
    torch.save(m.state_dict(), pa)
    torch.save({"model": b, "step": 3}, pb)
    rep2 = ns.diff(str(pa), str(pb))
    p = {q.name: q for q in rep2.params}["2.weight"]
    assert p.update_eff_rank is not None and p.update_eff_rank < 1.5
    assert {q.name for q in rep2.params if q.rel_change > 0} == {"2.weight"}
    assert "Low-rank updates" in rep2.summary()
    assert main(["diff", str(pa), str(pb), "--json"]) == 0


def test_diff_run_snapshots(runs):
    x, y = _data(n=512)
    torch.manual_seed(0)
    m = mlp()
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    with ns.inspect(
        m, opt, run="r", runs_dir=runs, snapshot_every=5, keep_snapshots=10, verbose=False, analyze=False
    ) as s:
        for i in range(12):
            loss = F.cross_entropy(m(x[:64]), y[:64])
            opt.zero_grad()
            loss.backward()
            opt.step()
    rep = ns.diff(f"{s.path}@5", f"{s.path}@10")
    assert rep.params and all(p.rel_change > 0 for p in rep.params if p.name.endswith("weight"))
