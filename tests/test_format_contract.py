"""The run format is a promise: docs/run_format_v1.json, and golden runs that must keep opening."""

import importlib.util
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

import neuralsurgeon as ns
from neuralsurgeon._stats import HIST_BINS, HIST_HI, HIST_LO, STAT_NAMES
from neuralsurgeon.store import FORMAT_VERSION, RunWriter

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = sorted((ROOT / "tests" / "fixtures" / "golden").iterdir())
CONTRACT = json.loads((ROOT / "docs" / "run_format_v1.json").read_text())

_spec = importlib.util.spec_from_file_location("golden_run", ROOT / "tools" / "golden_run.py")
golden_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden_run)

TYPES = {"int": int, "float": (int, float), "str": str, "bool": bool, "array": list, "object": dict, "null": type(None)}


def is_a(value, wanted: str) -> bool:
    return any(
        isinstance(value, TYPES[t]) and not (isinstance(value, bool) and t in ("int", "float"))
        for t in wanted.split("|")
    )


def strict(text: str):
    def refuse(constant):
        raise AssertionError(f"{constant} is not JSON")

    return json.loads(text, parse_constant=refuse)


def broken_promises(run: Path, contract: dict = CONTRACT) -> list[str]:
    """Where a run directory is not what the contract says."""
    out = []

    def check(where: str, entry: dict, part: dict) -> None:
        for key, wanted in part["required"].items():
            if key not in entry:
                out.append(f"{where}: no {key}")
            elif not is_a(entry[key], wanted):
                out.append(f"{where}: {key} is {entry[key]!r}, not {wanted}")
        for key, wanted in part.get("optional", {}).items():
            if key in entry and not is_a(entry[key], wanted):
                out.append(f"{where}: {key} is {entry[key]!r}, not {wanted}")
        out.extend(
            f"{where}: {key} is {entry[key]!r}, not one of {part[key]}"
            for key in ("status", "kind", "severity")
            if key in part and entry.get(key) not in part[key]
        )

    check("meta.json", strict((run / "meta.json").read_text()), contract["meta.json"])
    tensors = strict((run / "tensors.json").read_text())
    for i, t in enumerate(tensors):
        check(f"tensors.json[{i}]", t, contract["tensors.json"])
        if t["id"] != i:
            out.append(f"tensors.json[{i}]: id {t['id']}")
    for line in (run / "events.jsonl").read_text().splitlines():
        check("events.jsonl", strict(line), contract["events.jsonl"])
    for f in strict((run / "findings.json").read_text()):
        check("findings.json", f, contract["findings.json"])
    for table in ("stats", "hist", "scalars"):
        files = sorted((run / table).glob("*.parquet"))
        if not files:
            out.append(f"{table}: no file")
        for file in files:
            have = {f.name: str(f.type) for f in pq.read_schema(file)}
            for column, wanted in contract[table].items():
                if column in ("bins", "log10_abs_range"):
                    continue
                if have.get(column, "").replace("item: ", "element: ") != wanted:
                    out.append(f"{table}/{file.name}: {column} is {have.get(column)}, not {wanted}")
    return out


def same(a, b, where="") -> None:
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), where
        for k in a:
            same(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}[{i}]")
    else:
        assert a == b, where


def test_this_version_writes_the_contract(tmp_path):
    assert CONTRACT["format_version"] == FORMAT_VERSION, "a new format needs a contract and golden runs of its own"
    run = golden_run.record(tmp_path)
    assert broken_promises(run) == []


def test_contract_covers_what_the_code_knows():
    assert set(CONTRACT["stats"]) - {"step", "tensor"} == set(STAT_NAMES)
    assert CONTRACT["hist"]["bins"] == HIST_BINS
    assert CONTRACT["hist"]["log10_abs_range"] == [HIST_LO, HIST_HI]
    assert set(CONTRACT["tensors.json"]["kind"]) == set(ns.Run._KIND_PREF)


def test_the_check_sees_a_break(tmp_path):
    run = golden_run.record(tmp_path)
    meta = json.loads((run / "meta.json").read_text())
    del meta["steps"]
    meta["name"] = 3
    (run / "meta.json").write_text(json.dumps(meta))
    table = pq.read_table(run / "scalars" / "part-00000.parquet").rename_columns(["step", "key", "number"])
    pq.write_table(table, run / "scalars" / "part-00000.parquet")
    assert len(broken_promises(run)) == 3


@pytest.mark.parametrize("golden", GOLDEN, ids=lambda p: p.name)
def test_golden_run_opens_and_reads_the_same(golden):
    assert broken_promises(golden / "run") == []
    same(json.loads((golden / "expected.json").read_text()), golden_run.readings(golden / "run"))


@pytest.mark.parametrize("golden", GOLDEN, ids=lambda p: p.name)
def test_golden_run_analyzes(golden):
    # New detectors may add findings, and better ones may move a step; what broke the run stays found.
    found = {f["detector"] for f in ns.analyze(golden / "run", write=False)}
    assert "nonfinite" in found


@pytest.mark.parametrize("golden", GOLDEN, ids=lambda p: p.name)
def test_golden_run_resumes(golden, tmp_path):
    model, opt, sched = golden_run.model_and_optimizer()
    snap = ns.open(golden / "run").load_snapshot(16, model, opt, state={"sched": sched})
    assert snap["step"] == 16
    # 17 steps are done, and the learning rate halves every 5
    assert opt.param_groups[0]["lr"] == pytest.approx(0.1 * 0.5**3)
    assert sched.last_epoch == 17
    expected = json.loads((golden / "expected.json").read_text())["snapshot_weight"]
    assert model[0].weight.flatten().tolist() == expected


@pytest.mark.parametrize("golden", GOLDEN, ids=lambda p: p.name)
def test_run_from_before_format_version(golden, tmp_path):
    run = shutil.copytree(golden / "run", tmp_path / "run")
    meta = json.loads((run / "meta.json").read_text())
    del meta["format_version"]
    (run / "meta.json").write_text(json.dumps(meta))
    assert ns.open(run).num_steps == json.loads((golden / "expected.json").read_text())["num_steps"]


def test_reader_ignores_what_a_later_version_added(tmp_path):
    """Adding a key, a column or an event kind does not raise the format version, so it must not stop a reader."""
    run = golden_run.record(tmp_path)
    before = golden_run.readings(run)
    meta = json.loads((run / "meta.json").read_text())
    (run / "meta.json").write_text(json.dumps({**meta, "later": {"a": 1}}))
    tensors = json.loads((run / "tensors.json").read_text())
    (run / "tensors.json").write_text(json.dumps([{**t, "layout": "strided"} for t in tensors]))
    with (run / "events.jsonl").open("a") as f:
        f.write('{"step": 3, "type": "later_kind", "time": 1.0, "more": [1]}\n')
    for table in ("stats", "scalars", "hist"):
        file = run / table / "part-00000.parquet"
        t = pq.read_table(file)
        pq.write_table(t.append_column("later", t.column("step")), file)
    after = golden_run.readings(run)
    assert after.pop("events") == sorted([*before.pop("events"), "later_kind"])
    same(before, after)
    ns.analyze(run)


def test_json_files_are_json(tmp_path):
    """NaN and Infinity are not JSON: other languages' parsers refuse the whole file."""
    w = RunWriter(tmp_path / "r")
    w.write_json(
        "meta.json", {"config": {"a": float("nan"), "b": [np.float32("inf"), np.array([1.0, np.nan])]}, "n": 1}
    )
    w.add_event(0, "odd", value=float("-inf"), fine=0.5)
    w.close()
    assert strict((tmp_path / "r" / "meta.json").read_text()) == {
        "config": {"a": None, "b": [None, [1.0, None]]},
        "n": 1,
    }
    event = strict((tmp_path / "r" / "events.jsonl").read_text())
    assert event["value"] is None and event["fine"] == 0.5


def test_golden_runs_hold_nothing_private():
    for file in (f for g in GOLDEN for f in g.rglob("*") if f.is_file()):
        assert not re.search(rb"/home/|/root/|/Users/|@[\w-]+\.\w", file.read_bytes()), file


def test_golden_run_is_never_replaced(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["golden_run.py", GOLDEN[0].name])
    assert golden_run.main() == 1
    assert "never replaced" in capsys.readouterr().out
