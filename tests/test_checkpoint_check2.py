"""CKP-2: cases are exact in all three families, the programs see only what they may, and the judging."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "checkpoint_check"))

import ckp2
import ckp2_judge as judge
import torch
from ckp2_faults import BUILD, GATE, Fault, hidden, layers
from ckp2_world import FAMILIES, HELD, World, draw, network, new_run, planned_lr


@pytest.fixture(scope="module")
def world():
    return World("connected", 11, 0)  # a small one: 8 inputs, two layers of 128


def test_a_recorded_case_is_exact_and_the_view_is_narrow(world, tmp_path):
    memory = next(f for f in BUILD if f.name == "memory")
    case = ckp2.Case(world, tmp_path, memory, 100)
    assert sorted(case.digests) == list(HELD)
    assert all((case.digests[c] == world.digests[c]) == (c <= case.clean) for c in HELD)
    view = ckp2.View(case)
    assert set(vars(view)) == {"path", "model", "batches"}
    assert sum(len(b[0]) for b in view.batches) == 2048
    for program in ckp2.programs().values():
        assert program(ckp2.View(case))[0] in HELD
    assert ckp2.ours(view)[1]["before_break"] == case.clean
    assert ckp2.newest(view)[0] == 1500


def test_every_known_fault_works_in_every_family():
    assert len({f.name for f in (*BUILD, *GATE)}) == 32 and len(BUILD) == len(GATE) == 16
    for family in FAMILIES:
        cfg = draw(family, 3, 0) | {"batch": 16}
        small = World.__new__(World)
        small.cfg, small.name = cfg, "test"
        g = torch.Generator().manual_seed(0)
        if family == "transformer":
            small.table = torch.full((cfg["classes"],) * 3, 1 / cfg["classes"]).cumsum(-1)
        else:
            small.teach = network(cfg).requires_grad_(False)
        for f in (*BUILD, *GATE):
            assert f.group in ("data", "weights", "optimizer", "step") and 1 <= f.length <= 50
            for strength in f.strengths:
                model, opt = new_run(cfg, 1)
                small.step(model, opt, 0, 0)
                small.step(model, opt, 1, 0, (f, strength))
                assert all(p.isfinite().all() for p in model.parameters()), (f.name, family)
        assert len(hidden(model)) >= 1 and len(layers(model)) > len(hidden(model))
        x, y = small.examples("a", 5)
        assert Fault().batch(x, y, cfg["classes"], 1, g) == (x, y)


def test_an_older_choice_costs_its_distance():
    case = object.__new__(ckp2.Case)
    case.clean, case.branches = 900, {900: "a", 1000: "b"}
    case.world = type("W", (), {"lost": staticmethod(lambda x: {"a": 50, "b": None}[x])})
    assert case.lost(700) == 250 and case.lost(900) == 50 and case.lost(1000) is None


def test_planned_learning_rate():
    cfg = draw("connected", 1, 0) | {"lr": 1.0, "plan": "drop", "drop_at": 900}
    assert planned_lr(cfg, 899) == 1 and planned_lr(cfg, 900) == pytest.approx(1 / 3)
    assert planned_lr(cfg | {"plan": "warm-up"}, 2500) == pytest.approx(0.1)


def line(kind, number, clean, newest_lost, chosen, simple=None):
    flat = [[s, s, 1.0] for s in range(20, 2501, 20)]  # recovered after five measurements: needed = 1,600
    digests = {str(c): "x" for c in HELD}
    notes = {"before_break": clean, "damage": {"steps": 7} if clean < 1500 else None}
    choices = {p: {"snapshot": 1500, "notes": notes} for p in judge.PROGRAMS}
    choices["check"] = {"snapshot": chosen, "notes": notes}
    choices["simple-check"] = {"snapshot": simple or clean, "notes": notes}
    lost = {str(c): 0 if c == clean else newest_lost for c in range(clean, 1501, 100)}
    family = FAMILIES[number % 3]
    return {
        **{"case": f"{kind}-{family}-{number}", "kind": kind, "family": family, "newest_clean": clean},
        **{"undisturbed": flat, "undisturbed_digests": digests, "lost": lost, "choices": choices},
        **{"settings": {"plan": "constant"}, "worlds_drawn": 1},
        "digests": {c: "x" if int(c) <= clean else "y" for c in digests},
    }


def test_judging():
    healthy = [line("healthy", i, 1500, 0, 1500) for i in range(100)]
    good = [line(f"k{k}", i, 1000, 500 + k, 1000, 900) for k in range(8) for i in range(3)]
    r = judge.judge(good, healthy)
    check = r["rules"]["check"]
    assert check["F1"]["holds"] and check["F2"]["answer"] == "holds" and check["F2"]["share_closed"] == 1
    assert check["F3"]["holds"] and r["F4"]["holds"] and r["F4"]["average_saved"] == 100
    assert r["wrong"] == [] and r["beside"]["break_named_exactly"] == [24, 24]
    bad = [line(f"k{k}", i, 1000, 500 + k, 1500) for k in range(8) for i in range(3)]
    r = judge.judge(bad, healthy[:99])
    check = r["rules"]["check"]
    assert not check["F1"]["holds"] and check["F2"]["answer"] == "fails" and not check["F3"]["holds"]
    assert not r["F4"]["holds"] and r["rules"]["simple-check"]["F3"]["holds"]


def test_one_family_alone_can_fail():
    healthy = [line("healthy", i, 1500, 0, 1500) for i in range(100)]
    for x in [x for x in healthy if x["family"] == "transformer"][:4]:
        x["choices"]["check"]["snapshot"] = 900
    cases = [line(f"k{k}", i, 1000, 500, 1500 if i == 2 and k < 2 else 1000) for k in range(8) for i in range(3)]
    check = judge.judge(cases, healthy)["rules"]["check"]
    assert check["F1"]["newest_named"] == 96 and not check["F1"]["holds"]
    assert check["F3"]["unsafe_share"] < 0.1 and not check["F3"]["holds"]


def test_equal_savings_share_their_rank_although_they_are_floats():
    third = 1400 / 3
    kinds = {"a": {"x": 0.0, "y": third}, "b": {"x": third + 1000, "y": 1000.0}, "c": {"x": 1.0, "y": 0.0}}
    assert (third + 1000) - 1000 != third  # equal savings, unequal floats
    assert judge.compare(kinds, list(kinds), "y", ("x",))["x"]["p"] == 1.0  # 0.75 if they are ranked apart
