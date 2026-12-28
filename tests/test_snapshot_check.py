"""`check_snapshots`: it reads, says what it cannot tell, and leaves everything as it was."""

import copy
import hashlib
import json
import random
import subprocess
import sys

import pytest
import torch
from torch import nn

import neuralsurgeon as ns


def loss_fn(model, batch):
    return nn.functional.cross_entropy(model(batch[0]), batch[1])


def batches(n=8, seed=5):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        x = torch.randn(32, 6, generator=g)
        out.append((x, (x[:, 0] * x[:, 1] > 0).long()))
    return out


def network():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 24), nn.ReLU(), nn.Dropout(0.1), nn.Linear(24, 24), nn.ReLU(), nn.Linear(24, 2))


def record(tmp_path, *, make=None, fault=None, at=450, steps=701, model=None, close=True, **settings):
    model = model or network()
    opt = make(model) if make else torch.optim.Adam(model.parameters(), lr=1e-3)
    opts = opt if isinstance(opt, list) else [opt]
    options = {"snapshot_every": 100, "keep_snapshots": 20, "verbose": False, "analyze": False, "control": not close}
    session = ns.Session(model, optimizer=opt, runs_dir=tmp_path, **(options | settings)).start()
    for step, batch in enumerate(batches(steps, seed=1)):
        if fault and step == at:
            fault(model, opts[0])
        for o in opts:
            o.zero_grad()
        loss_fn(model, batch).backward()
        for o in opts:
            o.step()
    if close:
        session.close()
    return session, model, opt


def silence(model, opt):
    with torch.no_grad():
        model[0].bias[:16] = -1000.0


def blow_up_memory(model, opt):
    for st in opt.state.values():
        st["exp_avg_sq"].mul_(1000)


def restart_counter(model, opt):
    for st in opt.state.values():
        st["step"].fill_(1)


@pytest.fixture(scope="module")
def healthy(tmp_path_factory):
    return record(tmp_path_factory.mktemp("healthy"))


@pytest.fixture(scope="module")
def silenced(tmp_path_factory):
    return record(tmp_path_factory.mktemp("silenced"), fault=silence)


def files(path):
    return {
        str(f.relative_to(path)): hashlib.sha256(f.read_bytes()).hexdigest() for f in path.rglob("*") if f.is_file()
    }


def test_a_healthy_run_is_left_alone(healthy):
    session, model, _ = healthy
    for more in ((), (model, batches(), loss_fn)):
        report = ns.check_snapshots(session.path, *more)
        assert (report.advice, report.go_back_to, report.break_, report.damage) == ("go on", None, None, None)
        assert {s["verdict"] for s in report.snapshots} == {"no break found"}
        assert ("silent units" in report.not_checked) == (not more)


def test_it_finds_silent_units_and_says_go_back(silenced):
    session, model, _ = silenced
    report = ns.check_snapshots(session.path, model, batches(), loss_fn)
    assert (report.advice, report.go_back_to, report.before_break) == ("go back", 400, 400)
    assert report.break_["by"] == 500 and report.damage["estimate"] is True
    assert [s["verdict"] for s in report.snapshots] == ["before the break"] * 5 + ["after the break"] * 3
    assert "go back to step 400" in str(report)
    text = json.dumps(report.to_dict(), allow_nan=False)
    assert json.loads(text)["break"]["after"] == 400


@pytest.mark.parametrize("fault, sign", [(blow_up_memory, "adam squares"), (restart_counter, "adam steps")])
def test_the_books_of_adam_do_not_balance(tmp_path, fault, sign):
    session, *_ = record(tmp_path, fault=fault)
    report = ns.check_snapshots(session.path)
    assert report.before_break == 400
    assert sign in [x["sign"] for x in report.snapshots[5]["signs"]]
    assert report.damage["parts"]["adam memory"] > 0


def test_everything_stays_as_it_was(silenced):
    session, model, opt = silenced
    model.train()
    weights, memory = copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())
    before, state, python = files(session.path), torch.get_rng_state(), random.getstate()
    grads = [p.grad.clone() for p in model.parameters()]

    def noisy(model, batch):  # a loss that draws random numbers
        return loss_fn(model, batch) + 0 * torch.rand(()) * random.random()

    ns.check_snapshots(session.path, model, batches(), noisy)
    assert files(session.path) == before
    assert torch.equal(torch.get_rng_state(), state) and random.getstate() == python
    assert all(torch.equal(v, weights[k]) for k, v in model.state_dict().items())
    assert all(torch.equal(p.grad, g) for p, g in zip(model.parameters(), grads, strict=True))
    assert model.training and not any(m._forward_pre_hooks for m in model.modules())
    now = opt.state_dict()
    assert now["param_groups"] == memory["param_groups"]
    assert all(torch.equal(t, memory["state"][i][k]) for i, st in now["state"].items() for k, t in st.items())


def cannot_tell(report, words):
    assert (report.advice, report.go_back_to) == ("cannot tell", None)
    assert words in report.reason
    assert {s["verdict"] for s in report.snapshots} <= {"cannot tell"}
    json.dumps(report.to_dict(), allow_nan=False)


def test_a_running_run(tmp_path):
    session, *_ = record(tmp_path, steps=301, close=False)
    try:
        cannot_tell(ns.check_snapshots(session.path), "still going on")
    finally:
        session.close()
    assert ns.check_snapshots(session.path).advice == "go on"


def test_a_recording_of_something_else(tmp_path, healthy):
    session, model, _ = healthy
    other = network()
    with ns.inspect(other, optimizer=torch.optim.Adam(other.parameters()), runs_dir=tmp_path, verbose=False):
        cannot_tell(ns.check_snapshots(session.path, model, batches(), loss_fn), "recording is going on")


def test_damaged_and_missing_snapshots(tmp_path):
    session, *_ = record(tmp_path)
    f = ns.open(session.path).snapshot_path(300)
    whole = f.read_bytes()
    f.write_bytes(whole[: len(whole) // 2])
    cannot_tell(ns.check_snapshots(session.path), "step 300 cannot be read")
    f.unlink()
    cannot_tell(ns.check_snapshots(session.path), "missing: 300")
    for n in ns.open(session.path).snapshots()[1:]:
        ns.open(session.path).snapshot_path(n).unlink()
    cannot_tell(ns.check_snapshots(session.path), "1 snapshot")


def test_several_optimizers(tmp_path):
    def two(model):
        return [
            torch.optim.Adam(model[0].parameters()),
            torch.optim.Adam([*model[3].parameters(), *model[5].parameters()]),
        ]

    session, *_ = record(tmp_path, make=two)
    cannot_tell(ns.check_snapshots(session.path), "2 optimizers")


def test_frozen_weights(tmp_path):
    model = network()
    model[0].requires_grad_(False)
    session, *_ = record(
        tmp_path, model=model, make=lambda m: torch.optim.Adam([*m[3].parameters(), *m[5].parameters()])
    )
    cannot_tell(ns.check_snapshots(session.path), "frozen")
    cannot_tell(ns.check_snapshots(session.path, model, batches(), loss_fn), "frozen")


def test_an_optimizer_that_is_not_adam(tmp_path):
    session, *_ = record(tmp_path, make=lambda m: torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9), fault=silence)
    report = ns.check_snapshots(session.path)
    cannot_tell(report, "not Adam")
    assert "adam squares" in report.not_checked
    assert any(s["signs"] for s in report.snapshots)  # what it saw is still there


def test_a_model_that_does_not_fit(healthy):
    cannot_tell(ns.check_snapshots(healthy[0].path, nn.Linear(6, 2), batches(), loss_fn), "does not fit")
    cannot_tell(ns.check_snapshots(healthy[0].path, healthy[1], [], loss_fn), "no examples")
    with pytest.raises(ValueError, match="together"):
        ns.check_snapshots(healthy[0].path, healthy[1])


def test_the_light_profile_checks_no_books(tmp_path):
    session, *_ = record(tmp_path, profile="light")
    report = ns.check_snapshots(session.path)
    assert report.advice == "go on" and "adam squares" in report.not_checked


def test_coupled_weight_decay_is_not_checked_and_adamw_is(tmp_path):
    for kind, checked in ((torch.optim.Adam, False), (torch.optim.AdamW, True)):
        session, *_ = record(tmp_path / kind.__name__, make=lambda m, k=kind: k(m.parameters(), weight_decay=0.1))
        report = ns.check_snapshots(session.path)
        assert report.advice == "go on"
        assert ("adam squares" not in report.not_checked) == checked


def test_numbers_that_are_not_finite(tmp_path):
    def broken(model, opt):
        with torch.no_grad():
            model[3].weight[0, 0] = float("nan")

    session, model, _ = record(tmp_path, fault=broken)
    for more in ((), (model, batches(), loss_fn)):
        report = ns.check_snapshots(session.path, *more)
        assert (report.advice, report.go_back_to) == ("go back", 400)
        json.dumps(report.to_dict(), allow_nan=False)


def test_command_line(silenced):
    path = str(silenced[0].path)
    run = [sys.executable, "-m", "neuralsurgeon.cli", "snapshots", path]
    text = subprocess.run(run, capture_output=True, text=True, check=True).stdout
    assert "experimental" in text and "not checked: silent units (no model and examples given)" in text
    report = json.loads(subprocess.run([*run, "--json"], capture_output=True, text=True, check=True).stdout)
    assert report["experimental"] is True and len(report["snapshots"]) == 8


def test_it_is_not_part_of_analyze(silenced):
    assert "snapshots" not in {f["detector"] for f in ns.analyze(silenced[0].path, write=False)}
