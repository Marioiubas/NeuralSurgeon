"""Data-parallel recording with two CPU processes (gloo)."""

import contextlib
import json
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

import neuralsurgeon as ns
from neuralsurgeon.zoo import _data, mlp

pytestmark = pytest.mark.skipif(not dist.is_available(), reason="torch.distributed unavailable")


def _worker(rank, world, init, runs, mode, steps):
    dist.init_process_group("gloo", init_method=f"file://{init}", rank=rank, world_size=world)
    try:
        torch.manual_seed(0)
        m = mlp()
        model = m if mode == "unwrapped" else DDP(m)
        opt = torch.optim.SGD(model.parameters(), 0.1)
        x, y = _data()
        ctx = (
            ns.inspect(model, opt, run="dp", runs_dir=runs, verbose=False, weight_every=1)
            if mode != "rank0_only" or rank == 0
            else contextlib.nullcontext()
        )
        with ctx as s:
            if s is not None:
                s.surgeon.poll_interval = 0
            for i in range(steps):
                j = ((i * world + rank) * 32) % 512  # each rank its own shard
                loss = F.cross_entropy(model(x[j : j + 32]), y[j : j + 32])
                opt.zero_grad()
                loss.backward()
                opt.step()
                if mode == "local_lr" and rank == 1 and i == 9:
                    opt.param_groups[0]["lr"] = 0.05  # a change on one rank only
                if mode in ("surgery", "rank0_only") and rank == 0 and i == 4:
                    ns.surgery.send(s.path.parent, {"op": "lr", "value": 0.01}, wait=False)  # the group dir
                if mode in ("surgery", "rank0_only"):
                    time.sleep(0.01)
    finally:
        dist.destroy_process_group()


def _launch(tmp_path, mode, steps=20):
    tmp_path.mkdir(parents=True, exist_ok=True)
    runs = tmp_path / "runs"
    mp.spawn(_worker, args=(2, str(tmp_path / "init"), str(runs), mode, steps), nprocs=2, join=True)
    group = runs / "dp"
    ranks = sorted(p.name for p in group.iterdir())
    assert ranks == (["rank-0"] if mode == "rank0_only" else ["rank-0", "rank-1"])
    return group, [ns.open(group / r) for r in ranks]


def _desync(path):
    return [f for f in ns.analyze(path) if f["detector"] == "rank_desync"]


def test_ddp_per_rank_runs_in_sync(tmp_path):
    group, (r0, r1) = _launch(tmp_path, "ddp")
    assert (r0.meta["rank"], r0.meta["world_size"], r0.meta["coordinated"]) == (0, 2, True)
    assert r1.meta["rank"] == 1 and r1.meta["name"] == r0.meta["name"]
    l0, l1 = r0.scalar("loss")[1], r1.scalar("loss")[1]
    assert len(l0) == len(l1) == 20 and not (l0 == l1).all()  # different shards
    assert not _desync(group / "rank-0") and not _desync(group / "rank-1")
    assert len(ns.list_runs(tmp_path / "runs")) == 2


def test_unwrapped_model_and_local_change_are_caught(tmp_path):
    group, _ = _launch(tmp_path, "unwrapped")
    f = _desync(group / "rank-1")
    assert any("Gradients differ" in x["title"] for x in f) and any("drifted" in x["title"] for x in f)
    assert f[0]["severity"] == "error"

    group, _ = _launch(tmp_path / "b", "local_lr")
    f = _desync(group / "rank-1")
    assert [x for x in f if "drifted" in x["title"]] and not [x for x in f if "Gradients" in x["title"]]
    assert next(x for x in f if "drifted" in x["title"])["step"] == 10  # first step after the change


def test_surgery_applies_on_every_rank_at_the_same_step(tmp_path):
    group, (r0, r1) = _launch(tmp_path, "surgery", steps=40)
    ev = [[e for e in r.events if e["type"] == "surgery"] for r in (r0, r1)]
    assert len(ev[0]) == len(ev[1]) == 1, ev
    assert ev[0][0]["ok"] and ev[0][0]["step"] == ev[1][0]["step"] and ev[0][0]["ranks"] == 2
    lr0 = dict(zip(*r0.scalar("lr")))
    lr1 = dict(zip(*r1.scalar("lr")))
    assert lr0 == lr1 and 0.01 in lr0.values()
    assert not _desync(group / "rank-1")
    # the sender got its answer from rank 0
    out = list((group / "rank-0" / "control" / "outbox").glob("*.json"))
    assert out and json.loads(out[0].read_text())["ok"]


def test_surgery_refused_when_only_rank0_records(tmp_path):
    group, (r0,) = _launch(tmp_path, "rank0_only", steps=30)
    assert not [e for e in r0.events if e["type"] == "surgery"]  # nothing applied anywhere
    out = list((group / "rank-0" / "control" / "outbox").glob("*.json"))
    res = json.loads(out[0].read_text())
    assert res["ok"] is False and "only 1 of 2 ranks" in res["message"]


class _SilentStore:
    """A store on which rank 0 never publishes the session key."""

    def wait(self, keys, timeout):
        raise RuntimeError("Socket Timeout")

    def add(self, key, n):
        return 0


def test_rank_that_cannot_join_warns_and_records_event(tmp_path, monkeypatch):
    from neuralsurgeon import distributed as D

    monkeypatch.setattr(D, "world", lambda: (1, 2))
    monkeypatch.setattr(D, "_store", lambda: _SilentStore())
    model = mlp()
    opt = torch.optim.SGD(model.parameters(), 0.1)
    x, y = _data()
    with (
        pytest.warns(UserWarning, match="different numbers of sessions"),
        ns.inspect(model, opt, run="dp", runs_dir=tmp_path, verbose=False, analyze=False) as s,
    ):
        loss = F.cross_entropy(model(x[:32]), y[:32])
        loss.backward()
        opt.step()
    run = ns.open(s.path)
    assert s.path.name == "rank-1" and run.meta["coordinated"] is False
    ev = [e for e in run.events if e["type"] == "distributed"]
    assert len(ev) == 1 and "records alone" in ev[0]["problem"]
