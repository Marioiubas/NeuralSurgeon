"""The bug zoo is the benchmark: every planted bug must be diagnosed, and the
healthy run must produce no warnings or errors."""

import pytest

from neuralsurgeon.zoo import CASES, run_case, score


@pytest.mark.parametrize("name", list(CASES))
def test_zoo_case(name, runs):
    case = CASES[name]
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
