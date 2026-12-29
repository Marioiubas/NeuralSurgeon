"""B6c without a database, a cluster or a network: the plan, the aimed failure and the counters."""

from __future__ import annotations

import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1] / "experiments/business_lab"
sys.path[:0] = [str(LAB / p) for p in ("cut", "restart", "cluster", "employees", "customers")]
import cut_count  # noqa: E402
import cut_plan  # noqa: E402
import cut_recount  # noqa: E402
import cut_worker  # noqa: E402

EPISODES = [f"ep-{n:04}" for n in range(640)]
CHOICE = {"possible": EPISODES[:90], "effect_wanted": EPISODES[:340], "free": EPISODES[:30]}


def test_the_plan_is_the_registered_one():
    plan = cut_plan.part_a(CHOICE, EPISODES, 7, False)
    assert plan == cut_plan.part_a(CHOICE, EPISODES, 7, False) != cut_plan.part_a(CHOICE, EPISODES, 8, False)
    cells = Counter((n.partition("-")[0], r["moment"], r["failure"]) for n, rs in plan.items() for r in rs)
    assert sum(cells[k] == 12 for k in cells if k[0] == "notebook") == 20
    forget = {k[1:]: v for k, v in cells.items() if k[0] == "forget"}
    assert len(forget) == 12 and set(forget.values()) == {4} and not {"M1", "X5"} & {x for k in forget for x in k}
    assert cells["K5", "M1", "X2"] == 2 and cells["K4", "M4", "X3"] == 2
    tickets = [t for rs in plan.values() for r in rs for t in (r["ticket"], *r["beside"])]
    assert sorted(tickets) == EPISODES  # every ticket once
    assert all(r["ticket"] in CHOICE["effect_wanted"] for rs in plan.values() for r in rs)
    assert all(r["ticket"] in CHOICE["possible"] for n, rs in plan.items() if n.startswith("forget") for r in rs)


def test_the_plan_with_models_is_the_registered_one():
    plan = cut_plan.part_b(CHOICE, EPISODES[:300], 7, False)
    for system, (aimed, tickets) in {"flow": (54, 120), "free": (18, 30)}.items():
        rounds = plan[system]
        assert len(rounds) == aimed and sum(1 + len(r["beside"]) for r in rounds) == tickets
        assert set(Counter((r["moment"], r["failure"]) for r in rounds).values()) == {aimed // 9}


class Attempt:
    def __init__(self, tool, ok=True):
        self.done = [{"command": {"tool": tool}, "reply": {"ok": ok}}]
        self.notes: list = []

    def note(self, row):
        self.notes.append(row)


def aim(folder, moment, episode="ep-0001"):
    (folder / f"{episode}.aim").write_text(json.dumps({"moment": moment, "failure": "X1"}))
    return cut_worker.Aim(folder, episode)


@pytest.mark.parametrize(("moment", "place"), [("M3", "command-given"), ("M4", "results-stored")])
def test_only_the_first_attempt_waits_and_only_after_an_effect(tmp_path, moment, place):
    first, second = aim(tmp_path, moment), cut_worker.Aim(tmp_path, "ep-0001")
    assert first.first and not second.first
    at = tmp_path / "ep-0001.at"
    second.stop(Attempt("returns.open"), place)
    cut_worker.Aim(tmp_path, "ep-0002").stop(Attempt("returns.open"), place)
    first.stop(Attempt("orders.get"), place)
    first.stop(Attempt("returns.open", ok=False), place)
    assert not at.exists() and first.waiting
    thread = threading.Thread(target=first.stop, args=(Attempt("returns.open"), place))
    thread.start()
    while not at.exists():
        time.sleep(0.01)
    assert thread.is_alive()
    (tmp_path / "ep-0001.go").touch()
    thread.join(5)
    assert not thread.is_alive() and not first.waiting


@pytest.mark.parametrize("moment", ["M1", "M2"])
def test_inside_of_the_transaction_the_engine_waits(tmp_path, moment):
    a = aim(tmp_path, moment)
    assert a.pause({"tool": "orders.get"}) == {}
    assert a.pause({"tool": "returns.open"}) == {"pause": str(tmp_path / "ep-0001.x")}
    a.stop(Attempt("returns.open"), "command-given")
    assert a.pause({"tool": "returns.open"}) == {}  # once


def event(seq, kind, by, **payload):
    return {"seq": seq, "episode": "ep-0001", "ticket": "T-1", "lease": by, "type": kind, "payload": payload}


def opened(lease, machine):
    return {"lease": lease, "opened": False, "machine": machine}


def test_a_takeover_counts_only_on_another_machine_and_after_the_effect():
    effect = event(3, "return_opened", 1, order="O-1", line=1, qty=1, new_sku=None, reason="defective")
    leases = [event(1, "lease_taken", None, lease=1), event(5, "lease_taken", None, lease=2)]
    log = [opened(1, "worker-0"), opened(2, "worker-1")]
    count = cut_count.takeovers
    assert count([leases[0], effect, leases[1]], log, "worker-0") == {
        "all": 1,
        "elsewhere": 1,
        "after": 1,
        "elsewhere_after": 1,
    }
    same = count([leases[0], effect, leases[1]], [log[0], opened(2, "worker-0")], "worker-0")
    assert same["after"] == 1 and same["elsewhere"] == same["elsewhere_after"] == 0
    before = count([*leases, effect | {"seq": 7}], log, "worker-0")
    assert before["elsewhere"] == 1 and before["after"] == 0
    # Without its log nobody knows where an attempt ran, so it does not count.
    assert count([leases[0], effect, leases[1]], log[:1], "worker-0")["elsewhere"] == 0

    def meant(moment, failure, taken):
        return cut_count.hit_as_meant({"hit": True, "moment": moment, "failure": failure}, taken)

    assert meant("M1", "X1", before) and not meant("M3", "X1", before) and not meant("M3", "X1", same)
    assert meant("M3", "X4", same) and not meant("M3", "X4", before) and meant("M3", "X5", {})
    assert not cut_count.hit_as_meant({"hit": False, "moment": "M1", "failure": "X1"}, before)


def test_only_waits_on_the_other_machines_count_and_only_while_it_was_cut_off():
    pulse = [{"s": 0.1, "ok": True}, {"s": 4.0, "ok": True}]
    r = {"hit": True, "machine": "worker-0", "moment_clock": 100.0, "times": {"joined": 20.0}, "pulse": pulse}

    def wait(machine, began, s):
        return {"machine": machine, "began": began, "s": s}

    found = cut_count.waited(
        [r, {"hit": False}], [wait("worker-0", 101, 60), wait("worker-1", 90, 5), wait("worker-1", 119, 7)]
    )
    assert found == {"longest_s": 7, "pulses": 2, "commands": 1, "pulses_failed": 0}


def test_the_second_counter_finds_the_takeover_and_the_second_effect(tmp_path):
    goal = {"episode": "ep-0001", "ticket": "T-1", "action": "return", "order": "O-1", "line": 1, "qty": 1}
    made = {"order": "O-1", "line": 1, "qty": 1, "new_sku": None, "reason": "defective"}
    rows = [
        event(1, "lease_taken", None, lease=1),
        event(2, "return_opened", 1, **made),
        event(3, "lease_taken", None, lease=2),
        event(4, "return_opened", 2, **made),
        event(5, "ticket_closed", 2, resolution="done"),
    ]
    (tmp_path / "forget-M3-X1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rounds = {"rounds": [{"ticket": "ep-0001", "beside": []}]}
    (tmp_path / "forget-M3-X1.json").write_text(json.dumps(rounds))
    found = cut_recount.look(tmp_path, "forget-M3-X1", {"ep-0001": goal | {"reason": "defective"}})
    assert (found["second"], found["repeated"], found["leases"], found["leases_after"]) == (1, 1, 1, 1)
    assert found["not_ended"] == 0
