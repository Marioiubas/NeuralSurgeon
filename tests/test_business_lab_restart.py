"""B6b without a database, a cluster or a model: the notebook, the script, the faults, the counters."""

from __future__ import annotations

import importlib.util
import json
import socket
import struct
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1] / "experiments/business_lab"
sys.path[:0] = [str(LAB / p) for p in ("restart", "cluster", "employees", "customers")]
import restart_after_effect  # noqa: E402
import restart_attempt  # noqa: E402
import restart_count  # noqa: E402
import restart_faults as faults  # noqa: E402
import restart_recount  # noqa: E402
import restart_script  # noqa: E402
import restart_systems  # noqa: E402
import restart_worker  # noqa: E402
from restart_attempt import Attempt, Halted  # noqa: E402

GOAL = {"action": "return", "order": "O-1", "line": 1, "qty": 1, "reason": "defective", "new_sku": None}
CARD = {
    "episode": "ep-0001",
    "lang": "en",
    "action": "return",
    "product": "Scarf, red, size M",
    "qty": 1,
    "reason": "defective",
    "order": "O-1",
}


class Company:
    """In the place of `bizlab desk`: every effect is allowed, keys and leases work as in the engine."""

    def __init__(self) -> None:
        self.lease, self.over = 0, False
        self.keys: dict = {}
        self.book: list = []
        self.refused: list = []
        self.effects: list = []

    def ask(self, r):
        if r["op"] == "open":
            if self.over:
                return {"ended": True}
            self.lease += 1
            return {"ended": False, "lease": self.lease, "entries": [dict(e) for e in self.book]}
        if r["op"] == "note":
            if r["lease"] != self.lease:
                self.refused.append(r["entry"])
                return {"written": False}
            entry = json.loads(json.dumps(r["entry"]))
            assert not any((e["step"], e["part"]) == (entry["step"], entry["part"]) for e in self.book)
            self.book.append(entry | {"lease": r["lease"]})
            return {"written": True}
        if r["key"] in self.keys:
            command, reply = self.keys[r["key"]]
            return reply if command == r["command"] else {"ok": False, "code": "key-reuse", "data": None}
        if r["lease"] != self.lease:
            return {"ok": False, "code": "stale-lease", "data": None}
        reply = {"ok": True, "code": None, "data": {"key": r["key"]}}
        tool = r["command"]["tool"]
        if tool in restart_attempt.EFFECTS:
            self.effects.append(r["key"])
        self.over |= tool == "ticket.close"
        self.keys[r["key"]] = r["command"], reply
        return reply


@pytest.fixture(autouse=True)
def plain_tools(monkeypatch):
    monkeypatch.setattr(restart_attempt.employee_customer, "first_message", lambda card: "Please take it back.")
    monkeypatch.setattr(restart_attempt.employee_customer, "answer", lambda card, before: "I said so.")
    monkeypatch.setattr(restart_attempt.employee_tools, "_readable", lambda tool, data: data)


def attempt(company, arm, stop=lambda a, place: None, **more):
    log: list = []
    a = Attempt(company, "db", CARD, arm, restart_script.worker, log.append, stop, **more)
    return a, restart_script.Script(GOAL, a), log


def play(a, script, prompt=None):
    try:
        prompt = prompt or a.begin()
        while prompt:
            prompt = a.give(script.answer(prompt))
    except Halted:
        pass


def at(step, place):
    def stop(a, where):
        if (a.step, where) == (step, place):
            raise Halted

    return stop


PLACES = [(s, p) for s in (1, 2, 3) for p in restart_attempt.PLACES]


@pytest.mark.parametrize(("step", "place"), PLACES)
def test_with_the_notebook_nothing_is_done_twice(step, place):
    company = Company()
    play(*attempt(company, "notebook", at(step, place))[:2])
    second, script, log = attempt(company, "notebook")
    play(second, script)
    assert len(company.effects) == 1 and company.over
    assert second.over in ("ended", "already-ended")
    stored = [r for r in log if r.get("answer") and r["stored"]]
    assert len(stored) == second.replayed == (0 if second.over == "already-ended" else step)


def test_without_it_the_same_worker_repeats_its_effect():
    company = Company()
    play(*attempt(company, "forget", at(2, "command-given"))[:2])
    play(*attempt(company, "forget")[:2])
    assert len(company.effects) == 2 and not company.book


def test_an_answer_stored_too_late_is_found():
    company = Company()
    play(*attempt(company, "notebook", at(2, "command-given"), late_answers=True)[:2])
    play(*attempt(company, "notebook")[:2])
    assert len(company.effects) == 2


@pytest.mark.parametrize(("step", "place"), PLACES[:-2])
def test_an_attempt_that_comes_back_changes_nothing(step, place):
    company = Company()
    new: list = []

    def overtaken(a, where):
        if (a.step, where) == (step, place):
            new.append(attempt(company, "notebook"))

    old, script, _ = attempt(company, "notebook", overtaken)
    play(old, script)
    assert old.over == "replaced"
    assert all(e["lease"] == 1 for e in company.book)
    play(*new[0][:2])
    assert len(company.effects) == 1 and company.over


def test_another_prompt_or_command_than_the_stored_one_stops_the_attempt():
    company = Company()
    play(*attempt(company, "notebook", at(2, "results-stored"))[:2])
    kept = [dict(e) for e in company.book]
    company.book[1]["prompt_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="another prompt"):
        attempt(company, "notebook")[0].begin()
    company.book = kept
    company.book[2]["body"] = [company.book[2]["body"][0] | {"key": "9"}]
    with pytest.raises(RuntimeError, match="another command"):
        attempt(company, "notebook")[0].begin()


def test_the_accident_of_part_b_comes_right_after_the_first_effect():
    company = Company()
    a, script, log = attempt(company, "notebook", restart_systems.after_first_effect)
    play(a, script)
    assert len(company.effects) == 1 and log[-1]["halted"] == "command-given"
    assert ("answer", 2) in {(e["part"], e["step"]) for e in company.book}
    assert ("results", 2) not in {(e["part"], e["step"]) for e in company.book}


def test_the_script_uses_only_an_approval_of_its_own_conversation():
    refused = ["orders.reorder", {}, {"ok": False, "code": "approval"}]
    asked = ["approvals.request", {}, {"ok": True, "approval": "A-1", "granted": True}]
    again = [
        ["orders.list", {}, {"ok": True}],
        ["orders.get", {}, {"ok": True}],
        refused,
        ["approvals.request", {}, {"ok": False, "code": "repeated"}],
    ]
    goal = GOAL | {"action": "reorder"}
    assert restart_script.decide(goal, [refused, asked, *again], 2)[1]["approval"] == "A-1"
    assert restart_script.decide(goal, again, 0)[1]["approval"] is None


def test_the_faults_are_the_registered_ones():
    assert {k: v[:3] for k, v in faults.PLAN.items()} == {"flow": (120, 3, 12), "free": (30, 1, 8)}
    assert faults.names() == ["flow-0", "flow-1", "flow-2", "free-0"]
    for seed in range(20):
        for system, plan in faults.PLAN.items():
            rows = faults.schedule(seed, system, 0)
            assert rows == faults.schedule(seed, system, 0) and len(rows) == plan[2]
            often = Counter(r["fault"] for r in rows)
            assert set(often) == set(faults.KINDS) and max(often.values()) - min(often.values()) <= 1
    assert len({json.dumps(faults.schedule(s, "flow", 0)) for s in range(20)}) == 20


def event(seq, kind, by, key=None, **payload):
    place = {"seq": seq, "episode": "ep-0001", "ticket": "T-1", "lease": by, "cause": None}
    return place | {"type": kind, "command_key": key and f"ep-0001/{key}", "payload": payload}


def returned(seq, lease, key):
    row = {"ret": f"R-{seq}", "order": "O-1", "line": 1, "qty": 1, "new_sku": None, "reason": "defective"}
    return event(seq, "return_opened", lease, key, **row)


def given(lease, key, tool="returns.open", stored=False):
    row = {"lease": lease, "key": key, "command": {"tool": tool}, "reply": {"ok": True}}
    return row | {"stored": stored}


def test_a_repeat_is_told_from_a_mistake_of_the_worker():
    events = [returned(1, 1, "2"), returned(2, 2, "4")]
    count = restart_count.effects
    assert count(events, [given(1, "2"), given(2, "3", "orders.list"), given(2, "4")])["repeated"] == 1
    # With the notebook the second attempt has the answer to the first effect.
    assert count(events, [given(1, "2"), given(2, "2", stored=True), given(2, "4")]) == {
        "effects": 2,
        "repeated": 0,
        "own": 1,
    }
    assert count(events[:1], [given(1, "2")])["effects"] == 1
    # If the log of the attempt is lost, nothing speaks for it.
    assert count(events, [given(1, "2")])["repeated"] == 1


def test_late_entries_commands_and_gaps_are_found():
    events = [event(1, "lease_taken", 1, lease=1), event(5, "lease_taken", 2, lease=2)]
    late = event(6, "command_refused", 1, "3", code="stale-lease")
    assert restart_count.late_commands([*events, late]) == (1, 0)
    assert restart_count.late_commands([*events, returned(6, 1, "3")]) == (0, 1)
    entry = {"step": 1, "part": "answer", "lease": 1, "after_seq": 4, "body": {}}
    assert restart_count.late_entries([entry], events) == 0
    assert restart_count.late_entries([entry | {"after_seq": 6}], events) == 1
    steps = [(0, "results"), (1, "answer"), (1, "results"), (2, "answer")]
    book = [{"step": s, "part": p} for s, p in steps]
    assert restart_count.gaps(book) == 0
    assert restart_count.gaps([b for b in book if b != {"step": 1, "part": "results"}]) == 1
    assert restart_count.gaps([b for b in book if b != {"step": 1, "part": "answer"}]) == 1


def test_the_second_counter_needs_only_the_events():
    end = event(9, "ticket_closed", 2, "9", resolution="done")
    twice = restart_recount.one([returned(1, 1, "2"), returned(2, 2, "4"), end], GOAL)
    assert (twice["second"], twice["repeated"], twice["as_wanted"]) == (1, 1, False)
    once = restart_recount.one([returned(1, 1, "2"), end], GOAL)
    assert (once["second"], once["ended"], once["as_wanted"]) == (0, True, True)


def test_a_task_waits_for_a_slow_model_and_for_one_that_comes_back(monkeypatch):
    monkeypatch.setattr(restart_worker, "MODEL_S", 1.0)
    prompt = restart_attempt.Prompt("ep-0001/1/1", "", [])
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = server.getsockname()[1]

        def serve():
            for end in ("closed", "reset", "answered"):  # it dies twice with the question
                connection, _ = server.accept()
                with connection, connection.makefile() as lines:
                    lines.readline()
                    time.sleep(1.5)  # longer than one waits for a model that is not there
                    if end == "reset":
                        connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    if end == "answered":
                        connection.sendall(b'{"text": "yes"}\n')

        thread = threading.Thread(target=serve)
        thread.start()
        assert restart_worker.ask(port, prompt) == {"text": "yes"}
        thread.join()
    with pytest.raises(RuntimeError, match="no model"):
        restart_worker.ask(port, prompt)


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="no torch")
def test_sampling_is_the_registered_one_and_does_not_depend_on_the_batch():
    import torch
    from restart_model import TOP_K, Draw

    scores = torch.randn(1, 200, generator=torch.Generator().manual_seed(1)) * 2
    ordered = (scores[0] / 0.7).softmax(-1).sort(descending=True)
    share = ordered.values[:TOP_K] / ordered.values[:TOP_K].sum()
    nucleus = int((share.cumsum(0) - share < 0.8).sum())
    wanted = share[:nucleus] / share[:nucleus].sum()
    n = 4000
    drawn = Draw(list(range(n)))(None, scores.expand(n, -1)).argmax(-1)
    seen = torch.stack([(drawn == w).sum() for w in ordered.indices[:nucleus]])
    assert seen.sum() == n  # nothing outside of the nucleus
    assert (seen / n - wanted).abs().max() < 0.03
    alone = [int(Draw([s])(None, scores).argmax(-1)) for s in (5, 6, 7)]
    assert alone == drawn[5:8].tolist()


def test_takeovers_after_an_effect_are_counted_apart():
    log = [
        ("a", "lease_taken"),
        ("a", "return_opened"),
        ("a", "lease_taken"),
        ("b", "lease_taken"),
        ("b", "lease_taken"),
        ("b", "order_placed"),
    ]
    counted = restart_after_effect.takeovers([{"episode": e, "type": t} for e, t in log])
    assert counted == {"takeovers": 2, "after_an_effect": 1, "effects": 2, "effects_by_a_later_attempt": 1}
