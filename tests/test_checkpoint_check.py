"""CKP-1: cases are exact, the programs see only what they may, and the judging."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "checkpoint_check"))

import ckp1
import ckp1_judge as judge
from ckp1_check import check
from ckp1_faults import BUILD
from ckp1_world import HELD, World, draw, planned_lr


@pytest.fixture(scope="module")
def world():
    return World(9029, 0)  # a small one: 8 inputs, two layers of 64


def test_a_damaged_checkpoint_is_found(world):
    case = ckp1.Case(world, BUILD[3], 100)  # Adam's memory a hundred times too large
    assert sorted(case.digests) == list(HELD)
    assert all((case.digests[c] == world.digests[c]) == (c <= case.clean) for c in HELD)
    choice, notes = check(ckp1.View(case))
    assert choice == case.clean and "memory" in notes["breaks"][case.clean + 100]
    assert ckp1.newest(ckp1.View(case))[0] == 1500


def test_a_healthy_run_is_left_alone(world):
    view = ckp1.View(ckp1.Case(world))
    assert set(vars(view)) == {"record", "held", "settings", "exam"} and len(view.record) == 1500
    assert check(view)[0] == 1500


def test_an_older_choice_costs_its_distance():
    case = object.__new__(ckp1.Case)
    case.clean, case.branches = 900, {900: "a", 1000: "b"}
    case.world = type("W", (), {"lost": staticmethod(lambda x: {"a": 50, "b": None}[x])})
    assert case.lost(700) == 250 and case.lost(900) == 50 and case.lost(1000) is None


def test_planned_learning_rate():
    cfg = {**draw(1, 0), "lr": 1.0, "plan": "drop", "drop_at": 900}
    assert planned_lr(cfg, 899) == 1 and planned_lr(cfg, 900) == 0.1
    assert planned_lr({**cfg, "plan": "warm-up"}, 2500) == pytest.approx(0.1)


def line(kind, number, clean, newest_lost, check_choice):
    flat = [[s, s, 1.0] for s in range(20, 2501, 20)]  # recovered after five measurements: needed = 1,600
    digests = {str(c): "x" for c in HELD}
    choices = {p: {"checkpoint": 1500, "notes": {}} for p in judge.PROGRAMS}
    choices["check"]["checkpoint"] = check_choice
    lost = {str(c): 0 if c == clean else newest_lost for c in range(clean, 1501, 100)}
    return {
        **{"case": f"{kind}-{number}", "kind": kind, "newest_clean": clean, "undisturbed": flat, "lost": lost},
        **{"undisturbed_digests": digests, "choices": choices, "settings": {"plan": "constant"}, "worlds_drawn": 1},
        "digests": {c: "x" if int(c) <= clean else "y" for c in digests},
    }


def test_judging():
    healthy = [line("healthy", i, 1500, 0, 1500) for i in range(100)]
    good = [line(f"k{k}", i, 1000, 500 + k, 1000) for k in range(8) for i in range(3)]
    r = judge.judge(good, healthy)
    assert r["K1"] and r["K2"]["answer"] == "holds" and r["K2"]["share_closed"] == 1 and r["K3"]["holds"]
    assert r["wrong"] == []
    bad = [line(f"k{k}", i, 1000, 500 + k, 1500) for k in range(8) for i in range(3)]
    r = judge.judge(bad, healthy[:99])
    assert not r["K1"] and r["K2"]["answer"] == "fails" and not r["K3"]["holds"]
