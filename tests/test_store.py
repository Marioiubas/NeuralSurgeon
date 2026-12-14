"""Run directory format: version checks, schema tolerance, crash safety."""

import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from torch import nn

import neuralsurgeon as ns
from neuralsurgeon.store import FORMAT_VERSION, Run, RunWriter, UnsupportedFormatError, atomic_write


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


def _big_run(path, n_t=2000, n_s=300, parts=3):
    """A synthetic run with n_t tensors x n_s steps, its parts written out of step order."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from neuralsurgeon.store import FORMAT_VERSION, STAT_NAMES, _stats_schema

    (path / "stats").mkdir(parents=True)
    (path / "meta.json").write_text(json.dumps({"name": "big", "format_version": FORMAT_VERSION, "steps": n_s}))
    kinds = ["grad", "weight", "act"]
    (path / "tensors.json").write_text(
        json.dumps(
            [
                dict(id=i, name=f"l{i // 3}", kind=kinds[i % 3], module=f"l{i // 3}", module_type="Lin", order=i // 3)
                for i in range(n_t)
            ]
        )
    )
    rng = np.random.default_rng(0)
    for p, steps in enumerate(np.array_split(np.arange(n_s), parts)):
        st = np.repeat(steps, n_t).astype(np.int32)
        te = np.tile(np.arange(n_t), len(steps)).astype(np.int32)
        cols = {"step": st, "tensor": te, **{n: rng.random(len(st)).astype(np.float32) + 0.5 for n in STAT_NAMES}}
        cols["frac_nonfinite"] = np.zeros(len(st), np.float32)
        # later steps in lower-numbered files: the reader must not rely on file order
        pq.write_table(pa.table(cols, schema=_stats_schema()), path / "stats" / f"part-{parts - 1 - p:05d}.parquet")
    return path


def test_large_run_series_is_indexed(tmp_path):
    import time

    run = Run(_big_run(tmp_path / "big"))
    assert len(run.steps_col) == 2000 * 300
    # same answer as a full scan, for a few tensors
    for tid in (0, 1, 999, 1999):
        m = run.tensor_col == tid
        s, v = run.series(tid, "rms")
        order = np.argsort(run.steps_col[m], kind="stable")
        assert np.array_equal(s, run.steps_col[m][order]) and np.array_equal(v, run.stat_cols["rms"][m][order])
        assert np.array_equal(s, np.arange(300))
    s, v = run.series(5, "rms")
    v[:] = -1  # callers get copies
    assert run.series(5, "rms")[1].min() > 0
    # every tensor's series: a slice each, not a scan of 600k rows each (a scan took ~0.6 s here)
    t = time.perf_counter()
    for tid in range(len(run.tensors)):
        run.series(tid, "rms")
    assert time.perf_counter() - t < 0.25
    cut = run.until(100)
    assert np.array_equal(cut.series(7, "rms")[0], np.arange(100))
    assert np.array_equal(run.series(7, "rms")[0], np.arange(300))  # the original is untouched


def test_analyze_takes_an_open_run(tmp_path):
    from neuralsurgeon.analysis import analyze

    path = _big_run(tmp_path / "big", n_t=30, n_s=60, parts=2)
    run = Run(path)
    before = run.steps_col.copy()
    assert analyze(run, write=False) == analyze(path, write=False)
    assert np.array_equal(run.steps_col, before)
    analyze(run)  # write=True writes next to the run
    assert (path / "findings.json").exists()


def test_live_findings_reuse_cached_run_and_debounce(tmp_path, monkeypatch):
    from neuralsurgeon import analysis, server

    path = _big_run(tmp_path / "live", n_t=30, n_s=60, parts=2)
    calls = []
    monkeypatch.setattr(analysis, "analyze", lambda r, write=True: calls.append(r) or [])
    app = server.App(tmp_path)
    r1, r2 = Run(path), Run(path)
    app._live_findings(r1)
    assert calls == [r1]  # the open Run, not a path to re-read
    app._live_findings(r1)
    app._live_findings(r2)  # new data within the debounce window: cached findings
    assert calls == [r1]
    monkeypatch.setattr(server.App, "LIVE_FINDINGS_EVERY", 0.0)
    app._live_findings(r2)
    assert calls == [r1, r2]


def test_json_safe_replaces_non_finite_floats():
    import json
    import math

    from neuralsurgeon.store import json_safe

    obj = {"a": math.nan, "b": [1.0, math.inf, -math.inf], "c": (2, "x"), "d": {"e": 0.5}}
    out = json_safe(obj)
    assert out == {"a": None, "b": [1.0, None, None], "c": [2, "x"], "d": {"e": 0.5}}
    json.dumps(out, allow_nan=False)
