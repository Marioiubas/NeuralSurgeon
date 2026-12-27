"""ANR-1: the measure, the naming and the judging, and going back being exact."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "neural_recovery"))

import anr1
import anr1_judge as judge

SPIKE = {"teacher": 64, "lr": 3e-4, "strength": {"spike": 100, "units": 0.5}}


def line(losses, start=985):
    return {"losses": [[start + 5 + 20 * i, 0, v] for i, v in enumerate(losses)]}


def test_lost_steps_need_five_good_measurements_in_a_row():
    clean = {"losses": [[20 * i, 20 * i, 3000 - 20 * i] for i in range(1, 101)]}
    assert anr1.lost(clean, clean) == 0
    assert anr1.lost(line([1040] * 9), clean) == 1070 - 2000
    assert anr1.lost(line([None, 1040, 1040, 1040, 1040, 1040]), clean) == 1090 - 2000
    assert anr1.lost(line([None] * 9), clean) is None
    assert anr1.lost(line([2000] * 9), clean) is None


def table(values):
    """situation -> response -> lost steps; everything else loses 900."""
    return {
        k: {r: {s: values.get(k, {}).get(r, 900) + s for s in range(15)} for r in judge.RESPONSES}
        for k in anr1.SITUATIONS
    }


def test_a_choice_is_found_when_there_is_one():
    c = table(
        {"S1": {"back": 5}, "S2": {"repair": 50}, "S3": {"back-new": 5}, "S4": {"reinit": 20}, "S5": {"reset": 9}}
    )
    n = judge.names(c)
    assert n["best"] == {"S1": "back", "S2": "repair", "S3": "back-new", "S4": "reinit", "S5": "reset"}
    r = judge.judge(c, n)
    assert r["R2"]["holds"] and r["R3"]["holds"]
    assert r["R1"]["S2"]["holds"] and not r["R1"]["S3"]["holds"]


def test_no_choice_when_one_response_is_nearly_as_good_everywhere():
    c = table({k: {"repair": 60, "back" if k == "S1" else "reset": 5} for k in anr1.SITUATIONS})
    r = judge.judge(c, {**judge.names(c), "single": "repair"})
    assert r["R2"]["median_saved"] == 55 and not r["R2"]["holds"]


def test_a_fault_without_harm_leaves_the_judgement():
    c = table({k: {"nothing": 20} for k in ("S1", "S2")})
    n = judge.names(c)
    assert n["harmless"] == ["S1", "S2"] and set(n["best"]) == {"S3", "S4", "S5"}
    assert judge.judge(c, n)["R2"]["holds"] is None


def test_going_back_gives_the_undisturbed_run_and_recording_changes_nothing():
    clean = anr1.one(SPIKE, 1, None, anr1.NEAR, "nothing", record=True)
    plain = anr1.one(SPIKE, 1, None, anr1.NEAR, "nothing")
    assert clean["digests"] == plain["digests"] and clean["losses"] == plain["losses"]
    back = anr1.one(SPIKE, 1, "spike", anr1.NEAR, "back")
    back["digests"], plain["digests"] = ({str(k): v for k, v in x["digests"].items()} for x in (back, plain))
    assert anr1.lost(back, plain) == 5
    assert judge.check("S1", back, plain, 5) == []
    assert judge.check("S1", back, plain, 6) == ["V1"]


def test_reinit_finds_the_dead_units():
    run = anr1.one(SPIKE, 1, "units", (), "reinit")
    assert [o["ok"] for o in run["reinit"]] == [True] * 3
    assert all(o["units"] >= 64 for o in run["reinit"])
