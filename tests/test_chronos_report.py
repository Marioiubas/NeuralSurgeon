"""Faults found from outside, by the Chronos session: each test failed at 6f4e202."""

import json
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

import neuralsurgeon as ns
from neuralsurgeon.recorder import Session
from neuralsurgeon.store import RunWriter

L = torch.optim.lr_scheduler
SCHEDULERS = {
    "step": lambda o: L.StepLR(o, 7, 0.5),
    "cosine": lambda o: L.CosineAnnealingLR(o, 40),
    "warmup": lambda o: L.LambdaLR(o, lambda s: min(1.0, (s + 1) / 20)),
    "onecycle": lambda o: L.OneCycleLR(o, 1e-3, total_steps=60),
}


def setup(kind=None):
    torch.manual_seed(1)
    m = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU(), torch.nn.Linear(64, 4))
    o = torch.optim.AdamW(m.parameters(), lr=1e-3)
    return m, o, SCHEDULERS[kind](o) if kind else None


def batch(k):
    x = torch.randn(32, 16, generator=torch.Generator().manual_seed(1000 + k))
    return x, (x[:, 0] > 0).long()


def train(m, o, s, first, stop):
    for k in range(first, stop):
        x, y = batch(k)
        loss = F.cross_entropy(m(x), y)
        o.zero_grad()
        loss.backward()
        o.step()
        if s:
            s.step()


@pytest.mark.parametrize("kind", SCHEDULERS)
def test_t1_resuming_with_a_scheduler_is_exact(tmp_path, kind):
    m, o, s = setup(kind)
    with ns.inspect(
        m, o, run="r", runs_dir=tmp_path, snapshot_every=1, keep_snapshots=99, state={"s": s}, verbose=False
    ):
        train(m, o, s, 0, 30)
    want = [p.clone() for p in m.parameters()]
    wrong = []
    for snap in range(2, 28):
        m, o, s = setup(kind)
        ns.open(tmp_path / "r").load_snapshot(snap, model=m, optimizers=o, state={"s": s})
        train(m, o, s, snap + 1, 30)
        if not all(torch.equal(a, b) for a, b in zip(m.parameters(), want)):
            wrong.append(snap)
    assert wrong == []


def test_t2_verify_does_not_say_exact_when_it_compared_nothing(tmp_path):
    m, o, _ = setup()
    with ns.inspect(m, o, run="r", runs_dir=tmp_path, snapshot_every=1, keep_snapshots=99, verbose=False):
        train(m, o, None, 0, 6)

    def step_without_loss(m, o, b):
        o.zero_grad()
        F.cross_entropy(m(b[0]), b[1]).backward()
        o.step()

    r = ns.Replay(tmp_path / "r", m, o, step_without_loss, lambda k: batch(k + 500)).verify(1, 4)
    assert r.compared == 0 and r.status != "exact"


def test_t3_a_batch_that_could_not_be_written_is_in_the_record(tmp_path, monkeypatch):
    real, n = RunWriter._write_batch, []

    def full_disk(self, *a):
        n.append(1)
        if len(n) in (2, 3):
            raise OSError(28, "No space left on device")
        real(self, *a)

    monkeypatch.setattr(RunWriter, "_write_batch", full_disk)
    m, o, _ = setup()
    with ns.inspect(m, o, run="r", runs_dir=tmp_path, flush_every=10, verbose=False):
        train(m, o, None, 0, 60)
    r = ns.open(tmp_path / "r")
    assert r.meta["dropped_records"]["steps"] == 60 - len(r.scalar("loss")[0])


def test_t4_two_sessions_never_share_a_directory(tmp_path):
    a, b = (Session(*setup()[:2], run="job", runs_dir=tmp_path, verbose=False) for _ in range(2))
    a.start()
    b.start()
    a.close()
    b.close()
    assert a.path != b.path


REGISTER = """import sys
from neuralsurgeon.tune import adapters as A, registry as R
r = R.Registry(sys.argv[1])
if sys.argv[3] == 'warm': A.adapter_hash(sys.argv[2], 'b', r)
print('ready', flush=True); input()
print(A.register(sys.argv[2], name='bot', registry=r)['version'])
"""


@pytest.mark.parametrize("cache", ["cold", "warm"])
def test_t5_adapters_registered_at_once_get_their_own_versions(tmp_path, cache):
    bad = []
    for t in range(6):
        ps = []
        for i in range(2):
            d = tmp_path / f"{t}-src{i}"
            d.mkdir()
            (d / "adapter_config.json").write_text("{}")
            (d / "adapter_model.safetensors").write_bytes(f"w{i}".encode() * 1000)
            (d / "neuralsurgeon.json").write_text(json.dumps({"base_id": "b", "meta": {}}))
            ps.append(
                subprocess.Popen(
                    [sys.executable, "-c", REGISTER, str(tmp_path / f"{t}-home"), str(d), cache],
                    stdin=-1,
                    stdout=-1,
                    stderr=-1,
                    text=True,
                )
            )
            if cache == "warm":
                ps[-1].stdout.readline()
        if cache == "cold":
            for p in ps:
                p.stdout.readline()
        for p in ps:
            p.stdin.write("\n")
            p.stdin.flush()
        got = sorted(p.communicate()[0].strip() for p in ps)
        if got != ["1", "2"]:
            bad.append(got)
    assert bad == []
