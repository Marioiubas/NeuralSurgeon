"""The bug zoo is the benchmark: every planted bug must be diagnosed, and the
healthy run must produce no warnings or errors."""

import pytest

from neuralsurgeon.zoo import CASES, run_case, score


@pytest.mark.parametrize("name", list(CASES))
def test_zoo_case(name, runs):
    case = CASES[name]
    if case.skip_reason():
        pytest.skip(case.skip_reason())
    _, findings = run_case(name, runs_dir=runs, steps=150)
    serious = [(f["detector"], f["title"]) for f in findings if f["severity"] != "info"]
    assert score(findings, case.expected), f"{name}: expected {case.expected}, got {serious}"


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
