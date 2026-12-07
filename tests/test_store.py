"""Run directory format: version checks, schema tolerance, crash safety."""

import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from torch import nn

import neuralsurgeon as ns
from neuralsurgeon.store import FORMAT_VERSION, RunWriter, UnsupportedFormatError, atomic_write


def _record(runs, steps=8, sched=False, **kw):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    state = {}
    if sched:
        state["sched"] = torch.optim.lr_scheduler.StepLR(opt, 2)
    with ns.inspect(model, opt, run="r", runs_dir=runs, verbose=False, analyze=False, state=state, **kw) as s:
        for _ in range(steps):
            opt.zero_grad()
            model(torch.randn(16, 4)).pow(2).mean().backward()
            opt.step()
            if sched:
                state["sched"].step()
    return s.path, model, opt, state


def test_round_trip(runs):
    path, *_ = _record(runs)
    run = ns.Run(path)
    assert run.meta["format_version"] == FORMAT_VERSION
    assert run.tensors and len(run.steps_col) > 0
    assert np.isfinite(run.stat_cols["rms"]).all()


@pytest.mark.parametrize("bad", [FORMAT_VERSION + 1, 0, "2", True])
def test_unsupported_format_version(runs, bad):
    path, *_ = _record(runs)
    meta = json.loads((path / "meta.json").read_text())
    meta["format_version"] = bad
    (path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(UnsupportedFormatError, match="Upgrade NeuralSurgeon"):
        ns.Run(path)


def test_missing_stat_column_reads_as_nan(runs):
    path, *_ = _record(runs)
    for f in (path / "stats").glob("*.parquet"):
        t = pq.read_table(f)
        pq.write_table(t.drop(["absmax"]), f)
    run = ns.Run(path)
    assert np.isnan(run.stat_cols["absmax"]).all()
    assert np.isfinite(run.stat_cols["rms"]).all()


def test_torn_last_event_line_warns(runs):
    path, *_ = _record(runs)
    ev = path / "events.jsonl"
    good = json.dumps({"step": 1, "kind": "note"})
    ev.write_text(good + "\n" + '{"step": 2, "ki')
    with pytest.warns(UserWarning, match="incomplete last line"):
        run = ns.Run(path)
    assert run.events == [{"step": 1, "kind": "note"}]
    # a bad line in the middle is corruption, not a torn write
    ev.write_text('{"step": 2, "ki\n' + good + "\n")
    with pytest.raises(json.JSONDecodeError):
        ns.Run(path)


def test_atomic_write_leaves_old_file_on_failure(tmp_path):
    f = tmp_path / "x.json"
    f.write_text("old")

    def boom(tmp):
        tmp.write_text("half")
        raise RuntimeError("crash")

    with pytest.raises(RuntimeError):
        atomic_write(f, boom)
    assert f.read_text() == "old"
    assert not (tmp_path / "x.json.tmp").exists()


def test_snapshot_without_state_sidecar_falls_back(runs):
    path, model, opt, state = _record(runs, steps=8, sched=True, snapshot_every=3, keep_snapshots=100)
    run = ns.Run(path)
    snaps = run.snapshots()
    assert len(snaps) >= 2
    # simulate a crash between the newest snapshot and its sidecar
    (path / "snapshots" / f"state-{snaps[-1]:07d}.pt").unlink(missing_ok=True)
    with pytest.warns(UserWarning, match="no saved scheduler/scaler state"):
        snap = run.load_snapshot(model=model, optimizers=opt, state=state)
    assert snap["step"] < snaps[-1]
    # without state= the newest snapshot is still used
    assert run.load_snapshot(model=model, optimizers=opt)["step"] == snaps[-1]


def test_writer_pending_bytes_returns_to_zero(tmp_path):
    w = RunWriter(tmp_path / "r", flush_every=1)
    for step in range(200):
        w.add_stats(step, np.arange(50), np.ones((50, 12)))
        w.end_step()
    w.close()
    assert w.pending_bytes == 0
