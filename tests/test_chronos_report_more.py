"""The cases around the faults of test_chronos_report.py that its tests do not reach."""

import json
import subprocess
import sys
import warnings

import pytest
import torch
from test_chronos_report import SCHEDULERS, batch, setup, train

import neuralsurgeon as ns
from neuralsurgeon import store
from neuralsurgeon.recorder import Session
from neuralsurgeon.store import RunWriter, claim_dir

FULL = OSError(28, "No space left on device")


def record(tmp_path, kind=None, steps=30, surgery=None, **kw):
    m, o, s = setup(kind)
    kw = {"snapshot_every": 5, "keep_snapshots": 99, "verbose": False, **kw}
    with ns.inspect(m, o, run="r", runs_dir=tmp_path, state={"s": s} if s else None, **kw) as ses:
        for k in range(steps):
            for cmd in (surgery or {}).get(k, ()):
                assert ses.surgeon.apply(dict(cmd))["ok"]
            train(m, o, s, k, k + 1)
    return ses.path


def replay(path, kind):
    m, o, s = setup(kind)

    def step(m, o, b):
        loss = torch.nn.functional.cross_entropy(m(b[0]), b[1])
        o.zero_grad()
        loss.backward()
        o.step()
        s.step()
        return loss

    return ns.Replay(path, m, o, step, batch, state={"s": s})


def make_old(path):
    """Take out what the state sidecars of older versions did not have."""
    for f in (path / "snapshots").glob("state-*.pt"):
        side = torch.load(f, weights_only=True)
        del side["param_groups"]
        torch.save(side, f)


# ------------------------------------------------------------------ T1


@pytest.mark.parametrize("kind", SCHEDULERS)
def test_replay_with_a_scheduler_is_exact(tmp_path, kind):
    rp = replay(record(tmp_path, kind), kind)
    assert [rp.verify(a, b).status for a, b in ((6, 12), (13, 20), (21, 29))] == ["exact"] * 3


@pytest.mark.parametrize("kind", SCHEDULERS)
@pytest.mark.parametrize("at", [11, 12])  # 11: at the boundary right after snapshot 10
def test_replay_with_a_scheduler_and_an_lr_intervention_is_exact(tmp_path, kind, at):
    surgery = {at: [{"op": "lr", "value": 3e-4, "id": "x"}], at + 7: [{"op": "undo", "id": "x"}]}
    rp = replay(record(tmp_path, kind, surgery=surgery), kind)
    assert [rp.verify(a, b).status for a, b in ((6, 9), (11, 14), (16, 29), (21, 29))] == ["exact"] * 4


@pytest.mark.parametrize("kind", ["step", "cosine", "warmup"])
def test_an_older_snapshot_gets_its_rate_back_from_the_scheduler(tmp_path, kind):
    path = record(tmp_path, kind)
    make_old(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rp = replay(path, kind)
        assert [rp.verify(a, b).status for a, b in ((6, 12), (21, 29))] == ["exact"] * 2


def test_an_older_snapshot_warns_about_what_can_not_be_put_back(tmp_path):
    make_old(record(tmp_path, "onecycle"))
    m, o, s = setup("onecycle")
    with pytest.warns(UserWarning, match="momentum"):
        ns.open(tmp_path / "r").load_snapshot(10, model=m, optimizers=o, state={"s": s})
    assert o.param_groups[0]["lr"] == s.get_last_lr()[0]
    with pytest.warns(UserWarning, match="Pass the schedulers"):
        ns.open(tmp_path / "r").load_snapshot(10, model=m, optimizers=o)


def test_the_rate_is_right_without_passing_the_scheduler(tmp_path):
    record(tmp_path, "cosine")
    m, o, s = setup("cosine")
    train(m, o, s, 0, 11)
    want = o.param_groups[0]["lr"]
    m, o, _ = setup()
    ns.open(tmp_path / "r").load_snapshot(10, model=m, optimizers=o)
    assert o.param_groups[0]["lr"] == want


def sequence(o):
    lrs = torch.optim.lr_scheduler
    return lrs.SequentialLR(o, [lrs.OneCycleLR(o, 1e-3, total_steps=60), lrs.ConstantLR(o, 0.5)], [20])


class HoldsAFunction(torch.optim.lr_scheduler.StepLR):
    """As OneCycleLR in torch 2.1: the state includes a function."""

    def __init__(self, o):
        self.anneal_func = self.anneal
        super().__init__(o, 7, 0.5)

    @staticmethod
    def anneal(x):
        return x

    def state_dict(self):
        return {**super().state_dict(), "anneal_func": self.anneal_func}


@pytest.mark.parametrize("make", [sequence, HoldsAFunction])
def test_a_scheduler_that_keeps_functions_in_its_state_loads_without_trust(tmp_path, monkeypatch, make):
    monkeypatch.setitem(SCHEDULERS, "it", make)
    rp = replay(record(tmp_path, "it"), "it")
    assert [rp.verify(a, b).status for a, b in ((6, 12), (16, 29))] == ["exact"] * 2
    if make is HoldsAFunction:
        assert rp.state["s"].anneal_func(3) == 3  # its own function is still there


# ------------------------------------------------------------------ T2


def test_bisect_says_that_its_first_check_compared_nothing(tmp_path):
    path = record(tmp_path, "step")
    rp = replay(path, "step")
    with_loss = rp.train_step
    rp.train_step = lambda m, o, b: (with_loss(m, o, b), None)[1]
    notes = rp.bisect(lambda m, o, loss: False, record=False).notes
    assert any("train_step returned no loss" in n for n in notes)


# ------------------------------------------------------------------ T3


def lost(path):
    found = [f for f in ns.analyze(path, write=False) if f["detector"] == "lost_records"]
    return found[0] if found else None


@pytest.mark.parametrize("bad", [{2, 3}, {6}, {1}])  # in the middle, only the last one, the first one
def test_lost_batches_are_counted_and_the_run_is_not_healthy(tmp_path, monkeypatch, bad):
    real, n = RunWriter._write_batch, []

    def full_disk(self, *a):
        n.append(1)
        if len(n) in bad:
            raise FULL
        real(self, *a)

    monkeypatch.setattr(RunWriter, "_write_batch", full_disk)
    r = ns.open(record(tmp_path, steps=55, flush_every=10))
    assert len(n) == 6  # the last one, with 5 steps, is written by close()
    assert r.meta["dropped_records"]["steps"] == sum(5 if b == 6 else 10 for b in bad) == 55 - len(r.scalar("loss")[0])
    f = lost(r.path)
    assert f["severity"] == "warning" and f["step"] == 10 * (min(bad) - 1)
    assert f["evidence"]["gaps"] == [[10 * b - 10, min(10 * b, 55) - 1] for b in sorted(bad)]


def test_batches_dropped_from_a_full_queue_are_a_finding_too(tmp_path, monkeypatch):
    real = RunWriter.__init__
    monkeypatch.setattr(RunWriter, "__init__", lambda self, *a, **k: real(self, *a, **k, max_pending_bytes=1))
    path = record(tmp_path, steps=20, flush_every=10)
    assert ns.open(path).meta["dropped_records"]["steps"] == 20
    assert "queue" in lost(path)["evidence"]["reasons"][0]


def test_a_complete_run_has_no_such_finding(tmp_path):
    assert lost(record(tmp_path)) is None


class FullFile:
    """events.jsonl on a disk that is full after `room` bytes: the last write is a short one."""

    def __init__(self, f):
        self.f, self.room = f, 0

    def write(self, b):
        if self.room <= 0:
            raise FULL
        n = self.f.write(b[: self.room])
        self.room -= n
        return n

    def __getattr__(self, k):
        return getattr(self.f, k)


@pytest.mark.parametrize("again", [True, False])
def test_events_on_a_full_disk_do_not_end_the_training(tmp_path, again):
    m, o, _ = setup()
    with ns.inspect(m, o, run="r", runs_dir=tmp_path, verbose=False) as s:
        s._writer.add_event(0, "before")
        s._writer._events = full = FullFile(s._writer._events)
        full.room = 20
        train(m, o, None, 0, 3)
        s._writer.add_event(3, "during")
        s._writer.add_event(3, "during")
        if again:
            full.room = 10**6
        train(m, o, None, 3, 6)
    r = ns.open(tmp_path / "r")  # reads every line: half a line would be an error
    assert [e["type"] for e in r.events if e["type"] in ("before", "during")] == ["before"] + ["during"] * 2 * again
    assert r.meta["dropped_records"]["events"] == (0 if again else 2)
    assert (lost(r.path) is None) == again


def test_a_snapshot_that_can_not_be_written_does_not_end_the_training(tmp_path, monkeypatch):
    real = store.atomic_save

    def save(obj, path):
        if path.name in ("step-0000010.pt", "state-0000015.pt"):
            raise FULL
        real(obj, path)

    monkeypatch.setattr("neuralsurgeon.recorder.atomic_save", save)
    r = ns.open(record(tmp_path, "cosine"))
    assert r.meta["status"] == "ok" and r.snapshots() == [0, 5, 15, 20, 25]
    assert lost(r.path)["evidence"]["failed_snapshots"] == 2
    m, o, s = setup("cosine")
    with pytest.warns(UserWarning):  # the fallback to an older snapshot
        assert r.load_snapshot(15, model=m, optimizers=o, state={"s": s})["step"] == 5


def test_a_snapshot_asked_for_by_name_still_raises(tmp_path, monkeypatch):
    def save(obj, path):
        raise FULL

    m, o, _ = setup()
    with ns.inspect(m, o, run="r", runs_dir=tmp_path, verbose=False) as s:
        monkeypatch.setattr("neuralsurgeon.recorder.atomic_save", save)
        with pytest.raises(OSError):
            s.save_snapshot()


def test_a_run_whose_last_metadata_is_missing_is_not_ok(tmp_path, monkeypatch):
    m, o, _ = setup()
    s = Session(m, o, run="r", runs_dir=tmp_path, flush_every=2, verbose=False).start()
    train(m, o, None, 0, 6)

    def full(self, name, obj):
        raise FULL

    monkeypatch.setattr(RunWriter, "write_json", full)
    s.close()
    assert ns.open(tmp_path / "r").meta["status"] == "running"


def test_watch_reports_lost_records_without_holding_the_training(tmp_path, monkeypatch):
    def full_disk(self, *a):
        raise FULL

    monkeypatch.setattr(RunWriter, "_write_batch", full_disk)
    path = record(tmp_path, steps=20, flush_every=5, watch={"every": 5, "severity": "warning", "timeout": 60})
    r = ns.open(path)
    found = [f["detector"] for e in r.events if e["type"] == "watch_finding" for f in e["findings"]]
    assert found == ["lost_records"]
    assert not any(e.get("op") == "pause" for e in r.events)


# ------------------------------------------------------------------ T4

CLAIM = """import sys
from pathlib import Path
from neuralsurgeon.store import claim_dir
print('ready', flush=True); input()
for i in range(50): print(claim_dir(Path(sys.argv[1]), f'job{i}').name)
"""


def test_processes_claim_different_directories(tmp_path):
    cmd = [sys.executable, "-c", CLAIM, str(tmp_path)]
    ps = [subprocess.Popen(cmd, stdin=-1, stdout=-1, text=True) for _ in range(3)]
    for p in ps:
        p.stdout.readline()
    for p in ps:
        p.stdin.write("\n")
        p.stdin.flush()
    names = [n for p in ps for n in p.communicate()[0].split()]
    assert len(names) == len(set(names)) == 150


def test_claiming_inside_a_shared_group(tmp_path):
    got = [claim_dir(tmp_path, "g", inside=f"rank-{r}") for r in (0, 1, 0)]
    assert [str(p.relative_to(tmp_path)) for p in got] == ["g/rank-0", "g/rank-1", "g-2/rank-0"]


def test_a_refused_argument_leaves_no_directory(tmp_path):
    m, o, _ = setup()
    with pytest.raises((TypeError, ValueError)):
        Session(m, o, run="r", runs_dir=tmp_path, watch={"severity": "nonsense"}, verbose=False)
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------ T5


def test_registry_lock_is_reentrant_and_released(tmp_path):
    from neuralsurgeon.tune.registry import Registry

    a, b = Registry(tmp_path), Registry(tmp_path)
    with a.locked(), a.locked():
        a.put("bases", {"id": "x", "v": 1})
    with pytest.raises(RuntimeError), a.locked():
        raise RuntimeError
    with b.locked():
        assert b.put("bases", {"id": "x", "v": 2})["v"] == 1
    assert json.loads((tmp_path / "registry" / "bases" / "x.json").read_text())["v"] == 1
