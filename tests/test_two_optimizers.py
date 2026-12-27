"""Snapshots of trainings with several optimizers (T10): resuming is exact, or load_snapshot says that it may not be.

The model has dropout and batch norm, so that a snapshot which takes the random state or the
buffers at the wrong moment is found as well."""

import copy
import shutil
import warnings

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import neuralsurgeon as ns
from neuralsurgeon import store

N = 24
LRS = torch.optim.lr_scheduler


def setup(n=2):
    torch.manual_seed(1)
    m = nn.Sequential(
        nn.Linear(8, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Dropout(0.2), nn.Linear(16, 16), nn.Linear(16, 4)
    )
    parts = [[*m[0].parameters(), *m[1].parameters()], [*m[4].parameters()], [*m[5].parameters()]]
    if n == 2:
        parts = [parts[0], parts[1] + parts[2]]
    makes = [lambda p: torch.optim.AdamW(p, lr=1e-3), lambda p: torch.optim.SGD(p, lr=1e-2, momentum=0.9)]
    return m, [makes[i % 2](p) for i, p in enumerate(parts)]


def forward(m, k):
    x = torch.randn(16, 8, generator=torch.Generator().manual_seed(1000 + k))
    return F.cross_entropy(m(x), (x[:, 0] > 0).long())


def backward(m, opts, k):
    loss = forward(m, k)
    for o in opts:
        o.zero_grad()
    loss.backward()
    return loss


# One iteration of a training each; `opts` are the optimizers in the order of the setup.
def both(m, opts, k):
    loss = backward(m, opts, k)
    for o in opts:
        o.step()
    return loss


def accumulated(m, opts, k):
    for o in opts:
        o.zero_grad()
    for i in range(3):
        forward(m, 100 * k + i).backward()
    for o in opts:
        o.step()


def gan(m, opts, k):
    """A backward and a step for each optimizer in turn."""
    for o in opts:
        backward(m, opts, k)
        o.step()


def second_twice(m, opts, k):
    gan(m, opts, k)
    backward(m, opts, k)
    opts[1].step()


def second_rarely(m, opts, k):
    backward(m, opts, k)
    opts[0].step()
    if k % 5 == 4:
        backward(m, opts, k)
        opts[1].step()


def first_rarely(m, opts, k):
    """`opts[0]` makes one step, the others five: a step of the run is all of that."""
    backward(m, opts, k)
    opts[0].step()
    for i in range(5):
        backward(m, opts, 100 * k + i)
        for o in opts[1:]:
            o.step()


def second_accumulates(m, opts, k):
    """The gradients of `opts[1]` add up over four iterations."""
    opts[0].zero_grad()
    forward(m, k).backward()
    opts[0].step()
    if k % 4 == 3:
        opts[1].step()
        opts[1].zero_grad()


def second_joins_late(m, opts, k):
    backward(m, opts, k)
    opts[0].step()
    if k >= 7:
        opts[1].step()


def second_first(m, opts, k):
    """`opts[1]` steps before `opts[0]`, but not every time: its step belongs to the iteration that follows."""
    backward(m, opts, k)
    if k % 3 == 2:
        opts[1].step()
    opts[0].step()


def second_first_from_the_second_on(m, opts, k):
    """The first two iterations look like `opts[0], opts[1]`; the third shows that they were not."""
    for i in (1, 0):
        if i == 0 or k % 2:
            backward(m, opts, k)
            opts[i].step()


def second_first_except_once(m, opts, k):
    backward(m, opts, k)
    if k:
        opts[1].step()
    opts[0].step()


def now_and_then_without_the_first(m, opts, k):
    backward(m, opts, k)
    if k % 4 != 3:
        opts[0].step()
    opts[1].step()


def record(tmp_path, step, n=2, steps=N, every=1, given=True, **kw):
    m, opts = setup(n)
    kw = {"snapshot_every": every, "keep_snapshots": 99, "verbose": False, "blackbox_steps": 0, **kw}
    with ns.inspect(m, opts if given else None, run="r", runs_dir=tmp_path, **kw) as s:
        for k in range(steps):
            step(m, opts, k)
    return ns.open(s.path), full_state(m, opts)


def full_state(m, opts):
    return copy.deepcopy((m.state_dict(), [o.state_dict()["state"] for o in opts]))


def same(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    return a == b


def resume(run, snap, step, n=2, steps=N, more=lambda m, opts: None):
    """(state at the end, what was told) of a training that goes on from a snapshot."""
    m, opts = setup(n)
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        got = run.load_snapshot(snap, model=m, optimizers=opts, state=more(m, opts))["step"]
    assert got == snap
    for k in range(snap + 1, steps):
        step(m, opts, k)
    return full_state(m, opts), [str(w.message) for w in told]


def outcome(run, want, step, **kw):
    """Per snapshot: "exact", "told" (exact or not, there was a warning), or "SILENT"."""
    out = {}
    for s in run.snapshots():
        got, told = resume(run, s, step, **kw)
        out[s] = "told" if any("optimizer" in t for t in told) else "exact" if same(got, want) else "SILENT"
    return out


# ------------------------------------------------------------------ which cases are exact, which are told


@pytest.mark.parametrize("given", [True, False])  # False: inspect(model), which finds the optimizers itself
@pytest.mark.parametrize("step", [both, accumulated, gan, second_twice, first_rarely])
@pytest.mark.parametrize("n", [2, 3])
def test_resuming_is_exact_when_every_iteration_has_the_same_steps(tmp_path, step, n, given):
    run, want = record(tmp_path, step, n, given=given)
    assert outcome(run, want, step, n=n) == dict.fromkeys(range(N), "exact")


@pytest.mark.parametrize("given", [True, False])
@pytest.mark.parametrize(
    ("step", "joins", "told"),
    [
        # only the snapshots of iterations in which the second optimizer stepped can be in doubt
        (second_rarely, 4, {4, 9, 14, 19}),
        (second_first, 1, {1, 4, 7, 10, 13, 16, 19, 22}),
        # and they are not if both steps used the same backward pass
        (second_accumulates, 3, set()),
        (second_joins_late, 7, set()),
    ],
)
def test_what_is_in_doubt_is_told_and_the_rest_is_exact(tmp_path, step, joins, told, given):
    run, want = record(tmp_path, step, given=given)
    if not given:  # before its first step the session does not know the second optimizer, nor do the snapshots
        told = told | set(range(joins))
    assert outcome(run, want, step) == {s: "told" if s in told else "exact" for s in range(N)}
    assert "optimizer_order" in {e["type"] for e in run.events}


def test_a_step_counted_with_the_iteration_before_it_is_exact_after_all(tmp_path):
    """The warning says what holds: exact if the loop steps that optimizer after the first one."""
    run, want = record(tmp_path, second_rarely)
    got, told = resume(run, 9, second_rarely)
    assert same(got, want) and "after the first" in told[0]


@pytest.mark.parametrize(
    "step", [second_first_except_once, second_first_from_the_second_on, now_and_then_without_the_first]
)
def test_an_order_that_misleads_never_ends_silently_wrong(tmp_path, step):
    m, opts = setup()
    with ns.inspect(m, opts, run="r", runs_dir=tmp_path, snapshot_every=1, keep_snapshots=99, verbose=False):
        for k in range(N):
            step(m, opts, k)
    run, want = ns.open(tmp_path / "r"), full_state(m, opts)
    m, opts = setup()
    for s in run.snapshots():
        # the steps are counted on the first optimizer: compare with the iteration that had this one
        at = [k for k in range(N) if k % 4 != 3][s] if step is now_and_then_without_the_first else s
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            run.load_snapshot(s, model=m, optimizers=opts)
        for k in range(at + 1, N):
            step(m, opts, k)
        assert same(full_state(m, opts), want) or any("optimizer" in str(w.message) for w in told), s


# ------------------------------------------------------------------ schedulers, interventions, replay


def with_schedulers(m, opts, k):
    loss = both(m, opts, k)
    for s in with_schedulers.now:
        s.step()
    return loss


def schedulers(opts):
    with_schedulers.now = [LRS.OneCycleLR(opts[0], 1e-2, total_steps=60), LRS.StepLR(opts[1], 3, 0.5)]
    return dict(zip("ab", with_schedulers.now))


def test_a_scheduler_for_each_optimizer(tmp_path):
    m, opts = setup()
    kw = {"snapshot_every": 1, "keep_snapshots": 99, "verbose": False, "state": schedulers(opts)}
    with ns.inspect(m, opts, run="r", runs_dir=tmp_path, **kw):
        for k in range(N):
            with_schedulers(m, opts, k)
    run, want = ns.open(tmp_path / "r"), full_state(m, opts)
    got = outcome(run, want, with_schedulers, more=lambda m, opts: schedulers(opts))
    assert got == dict.fromkeys(range(N), "exact")


def replay(run, step=both):
    m, opts = setup()
    return ns.Replay(run, m, opts, step, lambda k: k)


def test_replay_and_verify_and_bisect(tmp_path):
    run, _ = record(tmp_path, both, every=5)
    rp = replay(run)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert [rp.verify(a, b).status for a, b in ((1, 4), (6, 12), (13, 20), (21, 23))] == ["exact"] * 4
        assert rp.run(7, 9).losses == {k: v for k, v in rp.verify(6, 9).recorded.items() if k >= 7}
        res = rp.bisect(lambda m, o, loss: rp_step(o) >= 13, record=False)
    assert (res.step, res.last_good_snapshot, res.reproduced) == (12, 10, True)


def rp_step(opts):
    return max((float(st["step"]) for st in opts[0].state.values()), default=0)


@pytest.mark.parametrize("cmd", [{"op": "lr", "value": 3e-4}, {"op": "lr_scale", "value": 0.5, "params": "0.*"}])
@pytest.mark.parametrize("at", [1, 11, 12])  # 1: before it is known which optimizers there are; 11: after snapshot 10
def test_replay_with_an_intervention(tmp_path, cmd, at):
    m, opts = setup()
    kw = {"snapshot_every": 5, "keep_snapshots": 99, "verbose": False}
    with ns.inspect(m, opts, run="r", runs_dir=tmp_path, **kw) as s:
        for k in range(N):
            if k == at - 1:
                s.surgeon.submit(cmd)
            both(m, opts, k)
    run = ns.open(tmp_path / "r")
    assert [(e["step"], e["ok"]) for e in run.events if e["type"] == "surgery"] == [(at, True)]
    rp = replay(run)
    assert [rp.verify(a, b).status for a, b in ((1, 9), (6, 14), (11, 23), (16, 23))] == ["exact"] * 4


# ------------------------------------------------------------------ mixed precision: steps that the scaler skips


@pytest.mark.parametrize("bad", [{0: 0}, {6: 0}, {6: 1}, {6: 0, 7: 1}, {0: 1, 9: 0}])
def test_a_scaler_that_skips_one_of_the_optimizers(tmp_path, bad):
    try:
        scaler_type = torch.amp.GradScaler
        scaler_type("cpu")
    except (AttributeError, TypeError):
        pytest.skip("this version of torch has no GradScaler for the CPU")

    def step(m, opts, k):
        scaler = step.scaler
        loss = forward(m, k)
        for o in opts:
            o.zero_grad()
        scaler.scale(loss).backward()
        if k in bad:
            opts[bad[k]].param_groups[0]["params"][0].grad[0] = float("inf")
        for o in opts:
            scaler.step(o)
        scaler.update()

    def state(m, opts):
        step.scaler = scaler_type("cpu", init_scale=64.0)
        return {"scaler": step.scaler}

    m, opts = setup()
    kw = {"snapshot_every": 1, "keep_snapshots": 99, "verbose": False, "state": state(m, opts)}
    with ns.inspect(m, opts, run="r", runs_dir=tmp_path, **kw):
        for k in range(12):
            step(m, opts, k)
    run, want = ns.open(tmp_path / "r"), full_state(m, opts)
    assert outcome(run, want, step, steps=12, more=state) == dict.fromkeys(range(12), "exact")


# ------------------------------------------------------------------ how a run ends


def test_the_last_snapshot_of_a_run(tmp_path):
    for steps in (1, 2, 11):  # 1: over before a second step shows what an iteration is
        run, want = record(tmp_path / str(steps), both, steps=steps, every=5)
        assert run.snapshots() == [k for k in (0, 5, 10) if k < steps]
        got, told = resume(run, run.snapshots()[-1], both, steps=steps)
        assert same(got, want) and not told


def test_no_snapshot_of_a_step_that_never_ran(tmp_path):
    """The statistics of the last optimizer are recorded in a step that is only begun."""
    run, _ = record(tmp_path, both, steps=20, every=5)
    assert run.snapshots() == [0, 5, 10, 15]


@pytest.mark.parametrize("how", ["max_steps", "stop"])
@pytest.mark.parametrize("after", [1, 8])
def test_a_run_that_is_ended_ends_with_the_whole_iteration(tmp_path, how, after):
    m, opts = setup()
    kw = {"max_steps": after} if how == "max_steps" else {}
    with ns.inspect(m, opts, run="r", runs_dir=tmp_path, snapshot_every=7, verbose=False, **kw) as s:
        for k in range(N):
            if how == "stop" and k == after - 1:
                s.surgeon.submit({"op": "stop"})
            both(m, opts, k)
        raise AssertionError("the run went on")
    run = ns.open(tmp_path / "r")
    assert run.snapshots()[-1] == after - 1 and run.num_steps <= after + 1
    assert [rp_step(opts[:1]), len(opts[1].state)] == [after, 4]
    m, opts = setup()
    for k in range(after):
        both(m, opts, k)
    for k in range(after, N):
        both(m, opts, k)
    got, told = resume(run, after - 1, both)
    assert same(got, full_state(m, opts)) and not told


@pytest.mark.parametrize("at", [0, 10])
def test_a_crash_between_the_optimizers_leaves_the_older_snapshots(tmp_path, at):
    def step(m, opts, k):
        backward(m, opts, k)
        opts[0].step()
        if k == at:
            raise KeyboardInterrupt
        opts[1].step()

    with pytest.raises(KeyboardInterrupt):
        record(tmp_path, step, every=5)
    run = ns.open(tmp_path / "r")
    assert run.snapshots() == ([0, 5] if at else [])
    _, want = record(tmp_path / "whole", both)
    if at:
        assert same(resume(run, 5, both)[0], want)


def test_a_kill_before_the_iteration_is_known_to_be_complete(tmp_path):
    """What is on the disk at any moment is complete, or says that it may not be."""
    m, opts = setup()
    seen = []

    def look():
        run = ns.open(tmp_path / "r")
        for s in run.snapshots():
            with warnings.catch_warnings(record=True) as told:
                warnings.simplefilter("always")
                m2, o2 = setup()
                run.load_snapshot(s, model=m2, optimizers=o2, restore_rng=False)
            seen.append((s, same(full_state(m2, o2), whole.get(s)) or bool(told)))

    whole = {}
    with ns.inspect(m, opts, run="r", runs_dir=tmp_path, snapshot_every=1, keep_snapshots=2, verbose=False) as s:
        s._write_live_meta()
        for k in range(8):
            backward(m, opts, k)
            opts[0].step()
            look()
            if k % 3 != 2:
                opts[1].step()
            whole[k] = full_state(m, opts)
            look()
    assert len(seen) > 10 and all(ok for _, ok in seen), seen


# ------------------------------------------------------------------ the rest


def test_a_snapshot_by_hand_between_two_optimizers_says_so(tmp_path):
    m, opts = setup()
    with ns.inspect(m, opts, run="r", runs_dir=tmp_path, verbose=False) as s:
        for k in range(6):
            backward(m, opts, k)
            opts[0].step()
            if k == 3:
                s.save_snapshot(k)
            opts[1].step()
            if k == 4:
                s.save_snapshot(k)
    want = full_state(m, opts)
    assert outcome(ns.open(tmp_path / "r"), want, both, steps=6) == {3: "told", 4: "exact"}


def test_older_snapshots_say_what_is_wrong_with_them(tmp_path):
    run, _ = record(tmp_path, both, every=5)
    for f in (run.path / "snapshots").glob("*.pt"):
        d = torch.load(f, weights_only=True)
        d.pop("iteration")
        torch.save(d, f)
    _, told = resume(run, 10, both)
    assert len(told) == 1 and "older version" in told[0] and "optimizer" in told[0]


@pytest.mark.parametrize("given", [True, False])
def test_the_optimizers_may_be_passed_in_another_order(tmp_path, given):
    """Without optimizers given to inspect(), their order in the snapshot is that of their first steps."""

    def step(m, opts, k):
        backward(m, opts, k)
        opts[1].step()
        opts[0].step()

    run, want = record(tmp_path, step, given=given)
    assert outcome(run, want, step) == dict.fromkeys(range(N), "exact")


def test_gradients_that_are_never_cleared(tmp_path):
    def step(m, opts, k):
        forward(m, k).backward()
        opts[0].step()
        opts[1].step()

    run, want = record(tmp_path, step)
    assert outcome(run, want, step) == dict.fromkeys(range(N), "exact")


def test_an_optimizer_that_the_session_does_not_know(tmp_path):
    m, opts = setup()
    with ns.inspect(m, opts[0], run="r", runs_dir=tmp_path, snapshot_every=5, verbose=False):
        for k in range(8):
            both(m, opts, k)
    run = ns.open(tmp_path / "r")
    assert any("SGD" in t for t in resume(run, 5, both)[1])
    m, opts = setup()
    with pytest.warns(UserWarning, match="optimizer"):
        run.load_snapshot(5, model=m, optimizers=opts[0])


def test_the_files_load_without_trust_and_a_single_optimizer_has_no_sidecar(tmp_path):
    run, _ = record(tmp_path, second_accumulates)
    for f in (run.path / "snapshots").glob("*.pt"):
        torch.load(f, weights_only=True)
    m, opts = setup()
    one = torch.optim.SGD(m.parameters(), lr=0.1)
    with ns.inspect(m, one, run="one", runs_dir=tmp_path, snapshot_every=2, verbose=False):
        for k in range(4):
            both(m, [one], k)
    assert sorted(f.name for f in (tmp_path / "one" / "snapshots").iterdir()) == [
        "step-0000000.pt",
        "step-0000002.pt",
    ]


def test_a_full_disk_does_not_end_the_training_or_leave_half_a_step_unmarked(tmp_path, monkeypatch):
    real, n = store.atomic_save, []

    def save(obj, path):
        n.append(path.name)
        if len(n) % 3 == 0:
            raise OSError(28, "No space left on device")
        real(obj, path)

    monkeypatch.setattr("neuralsurgeon.recorder.atomic_save", save)
    run, want = record(tmp_path, second_rarely)
    assert "snapshot_failed" in {e["type"] for e in run.events} and run.snapshots()
    assert "SILENT" not in outcome(run, want, second_rarely).values()


def test_replay_starts_from_the_snapshot_that_was_loaded(tmp_path):
    """load_snapshot(state=) goes back to an older snapshot when the newest has no scheduler state."""
    m, opts = setup()
    kw = {"snapshot_every": 5, "keep_snapshots": 99, "verbose": False, "state": schedulers(opts)}
    with ns.inspect(m, opts, run="r", runs_dir=tmp_path, **kw):
        for k in range(N):
            with_schedulers(m, opts, k)
    (tmp_path / "r" / "snapshots" / "state-0000010.pt").unlink()
    m, opts = setup()
    rp = ns.Replay(tmp_path / "r", m, opts, with_schedulers, lambda k: k, state=schedulers(opts))
    with pytest.warns(UserWarning, match="using snapshot 5"):
        assert rp.verify(11, 14).status == "exact"


# ------------------------------------------------------------------ backward passes and gradients left over


def own_passes(every=1, passes=(1, 1), clear="start", trail=0, own_each=True):
    """A backward pass for each optimizer in turn; `opts[1]` steps in every `every`-th iteration only."""

    def step(m, opts, k):
        for i, o in enumerate(opts):
            steps = i == 0 or k % every == every - 1
            if clear == "start" and (i == 0 or k % every == 0):
                o.zero_grad()
            for a in range(passes[i] if steps or own_each else 0):
                forward(m, 100 * k + 10 * i + a).backward()
            if steps:
                o.step()
                if clear == "after":
                    o.zero_grad()
        for a in range(trail):
            forward(m, 100 * k + 90 + a).backward()

    return step


@pytest.mark.parametrize("given", [True, False])
@pytest.mark.parametrize("clear", ["start", "after"])
@pytest.mark.parametrize("passes", [(1, 1), (2, 1), (1, 3)])
def test_an_optimizer_that_accumulates_over_several_iterations_is_told(tmp_path, passes, clear, given):
    """T11. Where it steps, its pass is over; where it does not, nothing tells to which iteration it belongs."""
    step = own_passes(4, passes, clear)
    run, want = record(tmp_path, step, given=given)
    got = outcome(run, want, step)
    assert "SILENT" not in got.values() and all(got[k] == "told" for k in range(N) if k % 4 != 3)


@pytest.mark.parametrize("given", [True, False])
@pytest.mark.parametrize("clear", ["start", "after", "never"])
@pytest.mark.parametrize("passes", [(1, 1), (3, 1), (1, 3), (2, 2)])
def test_accumulation_within_an_iteration_is_exact(tmp_path, passes, clear, given):
    step = own_passes(1, passes, clear)
    run, want = record(tmp_path, step, given=given)
    assert outcome(run, want, step) == dict.fromkeys(range(N), "exact")


def shared_passes(m, opts, k):
    """Two passes for both optimizers; the second one adds up four iterations of them."""
    opts[0].zero_grad()
    for a in range(2):
        forward(m, 100 * k + a).backward()
    opts[0].step()
    if k % 4 == 3:
        opts[1].step()
        opts[1].zero_grad()


def fewer_at_last(m, opts, k):
    """Plain accumulation; the last batches of an epoch are fewer."""
    for a in range(1 if k % 5 == 4 else 3):
        forward(m, 100 * k + a).backward()
    for o in opts:
        o.step()
        o.zero_grad()


@pytest.mark.parametrize("step", [shared_passes, fewer_at_last])
def test_plain_accumulation_needs_no_warning(tmp_path, step):
    run, want = record(tmp_path, step)
    assert outcome(run, want, step) == dict.fromkeys(range(N), "exact")


@pytest.mark.parametrize("every", [1, 3])
def test_a_pass_after_the_last_step_is_told(tmp_path, every):
    step = own_passes(every, clear="after", trail=1)
    run, want = record(tmp_path, step)
    assert "SILENT" not in outcome(run, want, step).values()


def killed(tmp_path, step, more=lambda k, s: None, **kw):
    """The state after a whole run, and per iteration what a kill at its end leaves on the disk."""
    m, opts = setup()
    kw = {"snapshot_every": 1, "keep_snapshots": 99, "verbose": False, **kw}
    with ns.inspect(m, opts, run="r", runs_dir=tmp_path, **kw) as s:
        s._write_live_meta()
        for k in range(8):
            step(m, opts, k)
            more(k, s)
            shutil.copytree(tmp_path / "r", tmp_path / f"k{k}", ignore=shutil.ignore_patterns("*.tmp"))
    return full_state(m, opts), {k: ns.open(tmp_path / f"k{k}") for k in range(1, 8)}


@pytest.mark.parametrize("step", [both, accumulated, gan, *(own_passes(clear=c) for c in ("start", "after", "never"))])
def test_the_newest_snapshot_after_a_kill_has_the_gradients_left_over(tmp_path, step):
    """T12. Without a warning, whether there are any or not."""
    want, runs = killed(tmp_path, step)
    for k, run in runs.items():
        got, told = resume(run, k, step, steps=8)
        assert same(got, want) and not told, (k, told)


@pytest.mark.parametrize("step", [own_passes(4), own_passes(4, clear="after"), own_passes(clear="after", trail=1)])
def test_after_a_kill_what_is_in_doubt_is_told(tmp_path, step):
    want, runs = killed(tmp_path, step)
    for k, run in runs.items():
        got, told = resume(run, k, step, steps=8)
        assert same(got, want) or told, k


def test_gradients_that_are_not_cleared_every_time_are_told_after_a_kill(tmp_path):
    def step(m, opts, k):
        for i, o in enumerate(opts):
            forward(m, 10 * k + i).backward()
            o.step()
            if k % 3:
                o.zero_grad()

    want, runs = killed(tmp_path, step)
    del runs[1]  # only one iteration was seen to its end: nothing shows yet that they differ
    for k, run in runs.items():
        got, told = resume(run, k, step, steps=8)
        assert same(got, want) or told, k


def test_a_snapshot_by_hand_has_the_gradients_left_over(tmp_path):
    step = own_passes(clear="after")
    want, runs = killed(tmp_path, step, lambda k, s: s.save_snapshot(k) if k in (3, 7) else None)
    assert same(resume(runs[3], 3, step, steps=8)[0], want)
    # at the end of an iteration in which the generator only accumulates, the caller knows more than the recorder
    step = own_passes(4)
    want, runs = killed(tmp_path / "by hand", step, lambda k, s: s.save_snapshot(k), snapshot_every=None)
    assert outcome(runs[7], want, step, steps=8)[5] == "exact"


@pytest.mark.parametrize("given", [True, False])
@pytest.mark.parametrize("clear", ["start", "after"])
def test_a_scaler_updated_after_each_optimizer(tmp_path, clear, given):
    try:
        scaler_type = torch.amp.GradScaler
        scaler_type("cpu")
    except (AttributeError, TypeError):
        pytest.skip("this version of torch has no GradScaler for the CPU")

    def step(m, opts, k):
        for i, o in enumerate(opts):
            if clear == "start":
                o.zero_grad()
            step.scaler.scale(forward(m, 10 * k + i)).backward()
            if (k, i) in ((4, 0), (6, 1), (9, 0), (9, 1)):
                o.param_groups[0]["params"][0].grad[0] = float("inf")
            step.scaler.step(o)
            step.scaler.update()
            if clear == "after":
                o.zero_grad()

    def state(m, opts):
        step.scaler = scaler_type("cpu", init_scale=64.0)
        return {"scaler": step.scaler}

    m, opts = setup()
    kw = {"snapshot_every": 1, "keep_snapshots": 99, "verbose": False, "state": state(m, opts)}
    with ns.inspect(m, opts if given else None, run="r", runs_dir=tmp_path, **kw):
        for k in range(12):
            step(m, opts, k)
    run, want = ns.open(tmp_path / "r"), full_state(m, opts)
    got = outcome(run, want, step, steps=12, more=state)
    assert list(got) == list(range(12)) and set(got.values()) == {"exact"}
    assert [int(s) for s, v in zip(*run.scalar("amp/skipped")) if v] == [4, 9]
