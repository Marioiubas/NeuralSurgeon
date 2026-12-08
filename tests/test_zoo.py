"""The bug zoo is the benchmark: every planted bug must be diagnosed, and the
healthy run must produce no warnings or errors."""

import pytest

from neuralsurgeon.zoo import CASES, diagnose, run_case


@pytest.mark.parametrize("name", list(CASES))
def test_zoo_case(name, runs):
    case = CASES[name]
    if case.skip_reason():
        pytest.skip(case.skip_reason())
    _, findings = run_case(name, runs_dir=runs, steps=150)
    serious = [(f["detector"], f["title"]) for f in findings if f["severity"] != "info"]
    ok, reason = diagnose(findings, case.expected, case.also)
    assert ok, f"{name}: {reason}; expected {case.expected} (also {case.also}), got {serious}"


def test_nan_origin_is_the_loss(runs):
    _, findings = run_case("nan_loss", runs_dir=runs, steps=150)
    f = next(f for f in findings if f["detector"] == "nonfinite")
    assert f["location"] == "loss"


def test_dead_relu_location(runs):
    _, findings = run_case("dead_relu", runs_dir=runs, steps=100)
    f = next(f for f in findings if f["detector"] == "dead_units")
    assert f["location"] == "3"  # the ReLU after the layer with the -4 bias
    assert f["evidence"]["dead_fraction"] > 0.9


def test_loss_spike_is_sign_safe():
    import numpy as np

    from neuralsurgeon.analysis import _loss

    class Stub:
        def __init__(self, loss):
            self.loss = np.asarray(loss, float)

        def scalar(self, key):
            return np.arange(len(self.loss)), self.loss

    rng = np.random.default_rng(0)
    neg = -2.0 + 0.01 * rng.standard_normal(200)  # a healthy, negative objective
    assert not [f for f in (_loss(Stub(neg)) or []) if "spike" in f.title]
    spiked = neg.copy()
    spiked[120] = 1.5  # jumps far above a negative median
    found = [f for f in _loss(Stub(spiked)) if "spike" in f.title]
    assert found and found[0].step == 120
    pos = 1.0 + 0.01 * rng.standard_normal(200)
    pos[150] = 1.6  # +60%: a bump, not a spike
    assert not [f for f in _loss(Stub(pos)) if "spike" in f.title]
    pos[150] = 3.0
    assert [f for f in _loss(Stub(pos)) if "spike" in f.title]


def test_strict_scoring_rules():
    def f(detector, severity="warning", **evidence):
        return {"detector": detector, "severity": severity, "evidence": evidence}

    assert diagnose([], None) == (True, "clean")
    assert not diagnose([f("dead_units")], None)[0]
    assert diagnose([f("dead_units"), f("loss_at_chance")], "dead_units", ("loss_at_chance",))[0]
    assert diagnose([f("dead_units"), f("loss_at_chance")], "dead_units")[1] == "unexpected: loss_at_chance"
    assert diagnose([f("loss_at_chance"), f("dead_units")], "dead_units")[1].startswith("ranked below")
    assert diagnose([f("x", "info")], "dead_units")[1] == "missed"
    # an info-only detector is caught when present and nothing is serious
    assert diagnose([f("input_scale", "info")], "input_scale") == (True, "caught (info)")
    assert diagnose([f("input_scale", "info"), f("dead_units")], "input_scale")[1] == "missed"
    crashed = [f("dead_units"), f("broken", "info", detector_error="boom")]
    assert diagnose(crashed, "dead_units") == (False, "detector crashed: broken")


def test_detector_crash_is_marked(tmp_path, monkeypatch):
    import neuralsurgeon as ns
    from neuralsurgeon import analysis

    path, _ = run_case("healthy", runs_dir=tmp_path, steps=60)

    def boom(run):
        raise RuntimeError("boom")

    monkeypatch.setitem(analysis._REGISTRY, "boom", boom)
    out = ns.analysis.analyze(path, write=False)
    assert diagnose(out, None) == (False, "detector crashed: boom")


def test_seed_and_profile(runs):
    import neuralsurgeon as ns

    p0, _ = run_case("healthy", runs_dir=runs, steps=30)
    p1, f1 = run_case("healthy", runs_dir=runs, steps=30, seed=1, profile="light")
    assert p1.name == "zoo-healthy-s1-light"
    assert diagnose(f1, None)[0]
    l0, l1 = ns.Run(p0).scalar("loss")[1], ns.Run(p1).scalar("loss")[1]
    assert l0[0] != l1[0]  # a different draw
    assert ns.Run(p1).meta["profile"] == "light"
    import neuralsurgeon.zoo as zoo

    assert zoo._SEED == 0  # restored
