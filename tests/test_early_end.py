"""Runs that end before their loop has finished the iteration (T13), and findings of a part of a run (T14)."""

import contextlib
import warnings

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import neuralsurgeon as ns
from neuralsurgeon import analysis

L = torch.optim.lr_scheduler
STEPS = 16


def setup(make, n=1):
    torch.manual_seed(1)
    m = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    parts = [m.parameters()] if n == 1 else [m[0].parameters(), m[2].parameters()]
    opts = [torch.optim.AdamW(p, lr=1e-2) for p in parts]
    return m, opts, {f"s{i}": make(o) for i, o in enumerate(opts)}


def always(k):
    return True


def per_epoch(k):
    return k % 4 == 3


def warmup_only(k):
    return k < 6


def train(m, opts, scheds, first, when=always, after_opt=lambda k: None, after_all=lambda k: None):
    for k in range(first, STEPS):
        x = torch.randn(16, 8, generator=torch.Generator().manual_seed(1000 + k))
        for o in opts:
            o.zero_grad()
        loss = F.cross_entropy(m(x), (x[:, 0] > 0).long())
        loss.backward()
        for o in opts:
            o.step()
        after_opt(k)
        if when(k):
            for s in scheds.values():
                s.step(*([loss.detach()] if isinstance(s, L.ReduceLROnPlateau) else []))
        after_all(k)


def end_and_resume(tmp_path, make, last, how, when=always, n=1, **kw):
    """(exact, what was said, step loaded) for a run that ends right after the optimizer step `last`."""
    m, opts, st = setup(make, n)
    train(m, opts, st, 0, when)
    want = [p.clone() for p in m.parameters()]
    m, opts, st = setup(make, n)

    def after_opt(k):
        if how == "ctrl-c" and k == last:
            raise KeyboardInterrupt
        if how == "stop" and k == last - 1:
            session.surgeon.submit({"op": "stop"})

    def after_all(k):
        if how == "later error" and k == last:
            m(torch.zeros(2, 8))
            raise RuntimeError("in the next iteration")

    kw = {"snapshot_every": 1, "keep_snapshots": 99, **({"max_steps": last + 1} if how == "max_steps" else {}), **kw}
    with (
        contextlib.suppress(KeyboardInterrupt, RuntimeError),
        ns.inspect(m, opts, run="r", runs_dir=tmp_path, verbose=False, state=st, **kw) as session,
    ):
        train(m, opts, st, 0, when, after_opt, after_all)
    return resume(tmp_path / "r", make, want, when, n)


def resume(path, make, want, when=always, n=1):
    m, opts, st = setup(make, n)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        step = ns.open(path).load_snapshot(model=m, optimizers=opts, state=st)["step"]
    train(m, opts, st, step + 1, when)
    exact = all(torch.equal(a, b) for a, b in zip(want, m.parameters()))
    # torch 2.1 has a deprecation warning of its own
    return exact, [str(w.message) for w in said if "TypedStorage" not in str(w.message)], step


MAKES = {
    "cosine": lambda o: L.CosineAnnealingLR(o, 30),
    "one cycle": lambda o: L.OneCycleLR(o, 0.05, total_steps=40),
    "sequential": lambda o: L.SequentialLR(o, [L.LinearLR(o, 0.1, total_iters=5), L.ExponentialLR(o, 0.9)], [5]),
    "chained": lambda o: L.ChainedScheduler([L.ConstantLR(o, 0.5, 6), L.ExponentialLR(o, 0.9)]),
}


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("how", ["max_steps", "stop", "ctrl-c"])
@pytest.mark.parametrize("make", MAKES.values(), ids=MAKES)
def test_the_missing_scheduler_step_is_made_and_told(tmp_path, make, how, n):
    exact, said, step = end_and_resume(tmp_path, make, 9, how, n=n)
    assert exact and step == 9 and len(said) == 1 and "it is made now" in said[0]


def test_the_only_snapshot_of_a_stopped_run_can_be_used(tmp_path):
    exact, said, step = end_and_resume(tmp_path, MAKES["cosine"], 9, "stop", snapshot_every=None)
    assert exact and step == 9 and said


@pytest.mark.parametrize("last", range(1, 14))
@pytest.mark.parametrize("how", ["max_steps", "ctrl-c"])
@pytest.mark.parametrize("when", [per_epoch, warmup_only])
def test_a_scheduler_that_does_not_step_every_time_is_told(tmp_path, when, how, last):
    exact, said, step = end_and_resume(tmp_path, lambda o: L.StepLR(o, 1, 0.5), last, how, when)
    assert said and step == last


def test_a_scheduler_that_needs_the_loss_is_told(tmp_path):
    _, said, _ = end_and_resume(tmp_path, lambda o: L.ReduceLROnPlateau(o, patience=0), 9, "max_steps")
    assert len(said) == 1 and "nothing tells" in said[0]


@pytest.mark.parametrize("when", [always, per_epoch, warmup_only])
@pytest.mark.parametrize("how", ["normal", "later error"])
def test_no_warning_when_the_iteration_was_finished(tmp_path, when, how):
    for last in (7, 9):
        exact, said, _ = end_and_resume(tmp_path / str(last), lambda o: L.StepLR(o, 1, 0.5), last, how, when)
        assert exact and not said


def test_a_loop_left_before_the_scheduler_steps(tmp_path):
    """`break` is a normal end, but not where the scheduler always steps next."""
    make = MAKES["cosine"]
    m, opts, st = setup(make)
    train(m, opts, st, 0)
    want = [p.clone() for p in m.parameters()]

    class Leave(Exception):
        pass

    def leave(k):
        if k == 9:
            raise Leave

    m, opts, st = setup(make)
    with (
        ns.inspect(m, opts, run="r", runs_dir=tmp_path, snapshot_every=1, verbose=False, state=st),
        contextlib.suppress(Leave),
    ):
        train(m, opts, st, 0, after_opt=leave)
    _, said, _ = resume(tmp_path / "r", make, want)
    assert len(said) == 1 and "nothing tells" in said[0]


@pytest.mark.parametrize("how", ["normal", "later error"])
def test_a_warm_up_that_is_over_at_the_last_step_gets_no_step_too_many(tmp_path, how):
    """`warmup_only` steps for the last time at step 5. This looks like the `break` above: told, but exact."""
    m, opts, st = setup(MAKES["cosine"])
    train(m, opts, st, 0, warmup_only)
    want = [p.clone() for p in m.parameters()]
    m, opts, st = setup(MAKES["cosine"])

    def end(k):
        if k == 6:
            if how == "later error":
                m(torch.zeros(2, 8))
                raise RuntimeError
            raise StopIteration

    with (
        contextlib.suppress(RuntimeError),
        ns.inspect(m, opts, run="r", runs_dir=tmp_path, snapshot_every=1, verbose=False, state=st),
        contextlib.suppress(StopIteration),
    ):
        train(m, opts, st, 0, warmup_only, after_all=end)
    exact, said, step = resume(tmp_path / "r", MAKES["cosine"], want, warmup_only)
    assert exact and step == 6 and said


def test_without_the_scheduler_the_rate_is_told(tmp_path):
    end_and_resume(tmp_path, MAKES["cosine"], 9, "max_steps")
    m, opts, _ = setup(MAKES["cosine"])
    with pytest.warns(UserWarning, match="nothing tells"):
        ns.open(tmp_path / "r").load_snapshot(model=m, optimizers=opts)


@pytest.mark.parametrize("ends", ["max_steps", "normal"])
def test_a_scaler_that_was_not_updated_is_told(tmp_path, ends):
    try:
        scaler = torch.amp.GradScaler("cpu", init_scale=8.0)
    except (AttributeError, TypeError):
        pytest.skip("this version of torch has no GradScaler for the CPU")
    m, (o,), _ = setup(MAKES["cosine"])
    kw = {"max_steps": 5} if ends == "max_steps" else {}
    with ns.inspect(m, o, run="r", runs_dir=tmp_path, snapshot_every=1, verbose=False, state={"a": scaler}, **kw):
        for _ in range(8):
            o.zero_grad()
            scaler.scale(m(torch.randn(4, 8)).square().mean()).backward()
            scaler.step(o)
            scaler.update()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        ns.open(tmp_path / "r").load_snapshot(model=m, optimizers=o, state={"a": scaler})
    assert any("ended early" in str(w.message) for w in said) == (ends == "max_steps")


@pytest.mark.parametrize("updated", [True, False])
@pytest.mark.parametrize("last", [0, 5])
def test_a_scaler_is_told_if_an_error_after_another_forward_pass_came_before_its_update(tmp_path, updated, last):
    try:
        scaler = torch.amp.GradScaler("cpu", init_scale=8.0)
    except (AttributeError, TypeError):
        pytest.skip("this version of torch has no GradScaler for the CPU")
    m, (o,), _ = setup(MAKES["cosine"])
    with (
        contextlib.suppress(RuntimeError),
        ns.inspect(m, o, run="r", runs_dir=tmp_path, snapshot_every=1, verbose=False, state={"a": scaler}),
    ):
        for k in range(8):
            o.zero_grad()
            scaler.scale(m(torch.randn(4, 8)).square().mean()).backward()
            scaler.step(o)
            if k == last and not updated:
                m(torch.zeros(2, 8))
                raise RuntimeError
            scaler.update()
            if k == last:
                m(torch.zeros(2, 8))
                raise RuntimeError
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        ns.open(tmp_path / "r").load_snapshot(model=m, optimizers=o, state={"a": scaler})
    assert any("ended early" in str(w.message) for w in said) == (not updated)


class Average:
    """An object of the user's own in ``state=``, which nothing can be said about."""

    def state_dict(self):
        return {"n": 1}

    def load_state_dict(self, sd):
        pass


@pytest.mark.parametrize("last", [0, 5])
def test_an_error_in_the_next_iteration_says_nothing_about_other_objects(tmp_path, last):
    m, opts, st = setup(MAKES["cosine"])
    state = {**st, "average": Average()}

    def fail(k):
        if k == last:
            m(torch.zeros(2, 8))
            raise RuntimeError

    with (
        contextlib.suppress(RuntimeError),
        ns.inspect(m, opts, run="r", runs_dir=tmp_path, snapshot_every=1, verbose=False, state=state),
    ):
        train(m, opts, st, 0, after_all=fail)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        ns.open(tmp_path / "r").load_snapshot(model=m, optimizers=opts, state=state)
    assert not [w for w in said if "ended early" in str(w.message)]


# ------------------------------------------------------------------ findings


def test_a_run_that_is_not_analyzed_has_no_findings_file(tmp_path, capsys):
    from neuralsurgeon.cli import main

    m, opts, st = setup(MAKES["cosine"])
    with ns.inspect(m, opts, run="r", runs_dir=tmp_path, flush_every=2, verbose=False, analyze=False) as s:

        def look(k):
            if k == 8:
                s.flush()
                (tmp_path / "r" / "findings.json").write_text("[]")  # as older versions did for a live run

        train(m, opts, st, 0, after_all=look)
    assert not (tmp_path / "r" / "findings.json").exists()
    main(["ls", str(tmp_path)])
    assert "not analyzed" in capsys.readouterr().out


def test_an_analysis_that_the_end_of_the_run_overtakes(tmp_path, monkeypatch):
    """It read a part of the run; when it is done, the run has ended: it looks again."""
    m, opts, st = setup(MAKES["cosine"])
    s = ns.Session(m, opts, run="r", runs_dir=tmp_path, flush_every=2, verbose=False, analyze=False).start()
    train(m, opts, st, 0)
    s.flush()
    seen = []

    def slow(run):
        seen.append(run.meta["status"])
        s.close()

    monkeypatch.setitem(analysis._REGISTRY, "slow", slow)
    ns.analyze(tmp_path / "r")
    assert seen == ["running", "ok"] and (tmp_path / "r" / "findings.json").exists()
