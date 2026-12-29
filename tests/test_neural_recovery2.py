"""ANR-2: branching is exact, the systems get only what they may see, and the judging."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "neural_recovery"))

import anr2
import anr2_judge as judge
import anr2_systems as systems
from anr2_faults import KNOWN, Fault
from anr2_strengths import checks, rules


@pytest.fixture(scope="module")
def world():
    return anr2.World(205)


def test_an_early_fault_is_undone_by_going_back(world):
    case = anr2.Case(205, KNOWN[3], 100, "early", world)
    assert checks(case) == []
    assert case.lost("back") == case.R - max(case.held)
    choice = anr2.decide(case, {"doctor": systems.doctor})["doctor"]
    assert choice["response"] == "back-new" and choice["wasted"] == 0
    assert choice["lost"] == case.lost("back-new")


def test_dead_units_are_found_and_a_healthy_run_is_left_alone(world):
    sick = anr2.Case(205, KNOWN[2], 0.5, "late", world)
    healthy = anr2.Case(205, None, None, "early", world)
    response, notes = systems.doctor(anr2.View(sick))
    assert response == "reinit" and "silent0" in notes["now"]
    assert systems.doctor(anr2.View(healthy))[0] == "nothing"
    view = anr2.View(sick)
    assert set(vars(view)) == {"R", "record", "now", "held", "exam", "tried", "_View__branch"}
    assert systems.try_out(view)[0] in systems.TRY and view.tried == dict.fromkeys(systems.TRY, 100)


class Broken(Fault):
    name, group, strengths, of_the_data, length = "broken", "data", (1, 2, 3), True, 60

    def before(self, model, opt, lr, strength, g):
        return lr


def test_rules_for_new_faults():
    assert rules(Broken()) == ["methods", "length"]


def kinds(doctor, simple=300):
    base = {**dict.fromkeys(anr2.RESPONSES, 900), "repair": 400, "simple": simple, "try": 500, "perfect": 50}
    return {f"k{i}": {**{w: v + i for w, v in base.items()}, "doctor": doctor(i)} for i in range(12)}


def test_judging():
    r = judge.judge(kinds(lambda i: 100))
    assert r["best_single"] == "repair" and r["D2"]["holds"] and r["D3"]["holds"]
    r = judge.judge(kinds(lambda i: 100, simple=150))
    assert not r["D2"]["holds"] and r["D3"]["holds"]
    r = judge.judge(kinds(lambda i: 1000 if i < 4 else -500))
    assert r["D3"]["right"] == 8 and not r["D3"]["holds"]
