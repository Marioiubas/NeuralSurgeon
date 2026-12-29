"""Campaign IV WS2 data: disjoint splits, determinism, and the baseline's calibration behaviour."""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WS2 = ROOT / "experiments" / "campaign4" / "ws2"


def _mod(name):
    spec = importlib.util.spec_from_file_location(f"ws2_{name}", WS2 / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


data = _mod("data")
baseline = _mod("baseline")


def test_build_is_deterministic_and_splits_are_disjoint():
    a, b = data.build(), data.build()
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    rep = data.sku_overlap_report(a)
    assert rep["test_unseen_sku"]["in_train"] == 0 and rep["test_unseen_sku"]["skus"] == 24
    assert rep["test_unseen_biz"]["in_train"] == 0
    assert rep["test_seen"]["in_train"] == rep["test_seen"]["skus"]


def test_committed_data_matches_the_generator():
    manifest = json.loads((ROOT / "benchmarks/open_models/campaign4/ws2/data/manifest.json").read_text())
    d = data.build()
    import hashlib

    for k, v in d.items():
        text = json.dumps(v, indent=1, ensure_ascii=False) + "\n"
        assert manifest["files"][k] == "sha256:" + hashlib.sha256(text.encode()).hexdigest(), k


def test_check_rejects_leaked_unseen_sku():
    d = data.build()
    leak = dict(d["test_unseen_sku"][0])
    d["train"] = [*d["train"], leak]
    try:
        data.check(d)
    except AssertionError:
        return
    raise AssertionError("an unseen-SKU item in training was not detected")


def test_baseline_on_calibration_and_gives_up_rather_than_guess():
    d = data.build()
    outs = baseline.run(d["calibrate"], d)
    assert all(o and json.loads(o) == r["expected"] for o, r in zip(outs, d["calibrate"], strict=True))
    r = dict(d["calibrate"][0], email="no order reference or product here")
    assert baseline.run([r], d) == [""]
