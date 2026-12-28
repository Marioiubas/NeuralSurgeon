"""Next to a finished run, findings.json is about all of it or it is missing (T15), and readers say when it is (T16)."""

import json

import pytest
import torch

import neuralsurgeon as ns
from neuralsurgeon import analysis
from neuralsurgeon.cli import main
from neuralsurgeon.mcp import Tools
from neuralsurgeon.server import App


class Training:
    """A run with a NaN at step 45."""

    def __init__(self, root, **kw):
        torch.manual_seed(0)
        self.m = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
        self.o = torch.optim.SGD(self.m.parameters(), lr=0.01)
        self.s = ns.Session(self.m, self.o, run="r", runs_dir=root, flush_every=10, verbose=False, **kw).start()
        self.path, self.file, self.k = root / "r", root / "r" / "findings.json", 0

    def until(self, stop):
        for k in range(self.k, stop):
            x = torch.randn(16, 4, generator=torch.Generator().manual_seed(k))
            self.o.zero_grad()
            loss = ((self.m(x) - x.sum(1, keepdim=True)) ** 2).mean()
            (loss * float("nan") if k == 45 else loss).backward()
            self.o.step()
        self.k = stop
        self.s.flush()
        self.s._write_live_meta()
        self.s._writer.drain(timeout=30.0)  # a thread writes; the analysis has to see all steps
        return self

    def looks_dead(self):
        """No heartbeat, as after a kill, or in a long evaluation."""
        (self.path / "control" / "live.json").unlink()
        return self


def test_a_live_run_is_analyzed_but_not_written(tmp_path, capsys):
    t = Training(tmp_path).until(50)
    assert any(f["detector"] == "nonfinite" for f in ns.analyze(t.path)) and not t.file.exists()
    main(["analyze", str(t.path)])
    assert "still running" in capsys.readouterr().err and not t.file.exists()
    main(["ls", str(tmp_path)])
    assert "(running)" in capsys.readouterr().out
    t.s.close()
    assert "nonfinite" in t.file.read_text()


def test_a_killed_run_is_analyzed_and_written(tmp_path, capsys):
    t = Training(tmp_path).until(50).looks_dead()
    main(["ls", str(tmp_path)])
    assert "not analyzed" in capsys.readouterr().out
    ns.analyze(t.path)
    assert "nonfinite" in t.file.read_text()
    t.s.close()


@pytest.mark.parametrize("room", [True, False])
@pytest.mark.parametrize("opened", [True, False])
def test_a_run_that_only_looked_dead_ends_during_the_write(tmp_path, monkeypatch, room, opened):
    t = Training(tmp_path, analyze=False).until(30).looks_dead()
    write = analysis.atomic_write

    def no_room(path, content):
        raise OSError(28, "No space left on device")

    def late(path, content):
        t.until(60).s.close()
        write(path, content)
        monkeypatch.setattr(analysis, "atomic_write", write if room else no_room)

    monkeypatch.setattr(analysis, "atomic_write", late)
    try:
        ns.analyze(ns.open(t.path) if opened else t.path)
    except OSError:
        assert not room
    assert t.file.exists() == room
    assert not room or "nonfinite" in t.file.read_text()


def test_findings_written_just_before_the_last_metadata_do_not_stay(tmp_path, monkeypatch):
    t = Training(tmp_path, analyze=False).until(30)
    writer = t.s._writer
    write = writer.write_json

    def last(name, obj):
        if name == "meta.json" and obj["status"] == "ok":
            t.file.write_text("[]")
        write(name, obj)

    monkeypatch.setattr(writer, "write_json", last)
    t.s.close()
    assert not t.file.exists()


def test_the_ui_and_the_mcp_server_say_that_a_run_was_not_analyzed(tmp_path):
    t = Training(tmp_path, analyze=False).until(60)
    t.s.close()
    app, tools = App(tmp_path), Tools(tmp_path)
    for runs in (app.runs({}), tools.list_runs()):
        assert [r["analyzed"] for r in runs] == [False]
    # Opening the run shows what the detectors find, and does not write.
    assert any(f["detector"] == "nonfinite" for f in app.run({"id": "r"})["findings"])
    assert any(f["detector"] == "nonfinite" for f in tools.get_findings("r"))
    assert not t.file.exists() and ns.open(t.path).findings() == []
    ns.analyze(t.path)
    (r,) = app.runs({})
    assert r["analyzed"] and r["counts"]["error"] > 0
    assert app.run({"id": "r"})["findings"] == json.loads(t.file.read_text())


def test_the_ui_does_not_keep_the_findings_of_the_live_run_when_it_has_ended(tmp_path):
    t = Training(tmp_path, analyze=False).until(30)
    app = App(tmp_path)
    assert app.run({"id": "r"})["findings"] == []
    t.until(60).s.close()
    assert any(f["detector"] == "nonfinite" for f in app.run({"id": "r"})["findings"])


def test_a_run_that_was_busy_for_long_beats_again_before_it_ends(tmp_path, monkeypatch):
    """Without a heartbeat an analysis would take the closing run for a dead one, and write."""
    t = Training(tmp_path, analyze=False).until(30).looks_dead()
    writer, write, there = t.s._writer, t.s._writer.write_json, []

    def last(name, obj):
        if name == "meta.json":
            ns.analyze(t.path)
            there.append(t.file.exists())
        write(name, obj)

    monkeypatch.setattr(writer, "write_json", last)
    t.s.close()
    assert there == [False] and not (t.path / "control" / "live.json").exists()


def test_a_run_whose_last_metadata_finds_no_room_does_not_look_live(tmp_path, monkeypatch):
    t = Training(tmp_path).until(50)

    def no_room(name, obj):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(t.s._writer, "write_json", no_room)
    t.s.close()
    assert not (t.path / "control" / "live.json").exists()
    ns.analyze(t.path)
    assert "nonfinite" in t.file.read_text()


def test_the_command_line_says_when_findings_are_about_the_steps_so_far(tmp_path, capsys):
    t = Training(tmp_path).until(30)
    main(["analyze", str(t.path)])
    out = capsys.readouterr()
    assert "so far" in out.out and "still running" in out.err
    t.looks_dead()
    main(["analyze", str(t.path)])
    out = capsys.readouterr()
    assert "so far" in out.out and "killed" in out.err
    main(["analyze", str(t.path), "--json"])
    assert json.loads(capsys.readouterr().out) == []
    t.s.close()
    main(["analyze", str(t.path)])
    out = capsys.readouterr()
    assert "so far" not in out.out and not out.err
