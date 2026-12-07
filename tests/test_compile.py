"""torch.compile: same names as eager, and no graph breaks by default."""

import pytest
import torch
import torch.nn.functional as F

import neuralsurgeon as ns
from neuralsurgeon.zoo import _data, mlp

dynamo = pytest.importorskip("torch._dynamo")
from torch._dynamo.utils import counters  # noqa: E402


def _train(model, opt, runs, steps=6, **kw):
    x, y = _data()
    with ns.inspect(model, opt, runs_dir=runs, verbose=False, analyze=False, snapshot_every=3, **kw) as s:
        for _ in range(steps):
            loss = F.cross_entropy(model(x[:64]), y[:64])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return ns.open(s.path)


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    dynamo.reset()
    counters.clear()
    yield
    dynamo.reset()


def test_compiled_model_keeps_one_graph_and_eager_names(runs):
    torch.manual_seed(0)
    m = mlp()
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    r = _train(torch.compile(m, backend="eager"), opt, runs)

    assert sum(counters["graph_break"].values()) == 0, dict(counters["graph_break"])
    assert r.meta["compiled"] is True
    names = {t.name for t in r.tensors}
    assert "0.weight" in names and not any("_orig_mod" in n for n in names)
    kinds = {t.kind for t in r.tensors}
    assert {"grad", "weight", "update", "opt"} <= kinds and "act" not in kinds
    assert len(r.scalar("loss")[0]) == 6

    # snapshots load into the eager model
    snap = sorted((r.path / "snapshots").glob("step-*.pt"))[0]
    state = torch.load(snap, weights_only=True)
    mlp().load_state_dict(state["model"])


def test_compiled_model_activations_on_request(runs):
    torch.manual_seed(0)
    m = mlp()
    opt = torch.optim.SGD(m.parameters(), 0.1)
    r = _train(torch.compile(m, backend="eager"), opt, runs, capture=("act", "grad"))
    kinds = {t.kind for t in r.tensors}
    assert "act" in kinds and "grad" in kinds
    assert any(t.name == "0" and t.kind == "act" for t in r.tensors)


def test_eager_model_is_not_marked_compiled(runs):
    m = mlp()
    r = _train(m, torch.optim.SGD(m.parameters(), 0.1), runs, steps=2)
    assert r.meta["compiled"] is False and "act" in {t.kind for t in r.tensors}
