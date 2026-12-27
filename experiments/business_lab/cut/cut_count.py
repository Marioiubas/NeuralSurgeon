"""Counts the raw files of `B6C_REGISTRATION.md`. Uses neither the engine nor the evaluator; the evaluator's word comes
in as a file of `bizlab marks`.

    python cut_count.py a|b OUT MARKS [small] > a.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("restart", "employees")]
from restart_count import (  # noqa: E402
    MOST_ANSWERS,
    effects,
    ended,
    gaps,
    is_effect,
    late_commands,
    late_entries,
    notebook,
    of_tickets,
    rows,
)

Json = dict[str, Any]
ELSEWHERE = ("X1", "X2", "X3")
LONGEST_S = 15.0  # A5
#: Hits in a cell (A2), old attempts alive (A3), tickets with a repeated effect in `forget` (A4); B2.
NEEDED = {False: (10, 10, 8), True: (1, 1, 1)}
MODEL_TAKEN = {"flow": 24, "free": 9}


def takeovers(mine: list[Json], log: list[Json], hit: str | None) -> Json:
    """Later leases of a ticket: on any machine, on another one than the first, and which came after an effect."""
    where = {r["lease"]: r["machine"] for r in log if "opened" in r}
    first = min((e["seq"] for e in mine if is_effect(e)), default=None)
    found: Counter[str] = Counter()
    for e in mine:
        if e["type"] != "lease_taken" or e["payload"]["lease"] < 2:
            continue
        other = where.get(e["payload"]["lease"]) not in (hit, None)
        after = first is not None and first < e["seq"]
        found["all"] += 1
        found["elsewhere"] += other
        found["after"] += after
        found["elsewhere_after"] += other and after
    return dict(found)


def hit_as_meant(r: Json, taken: Json) -> bool:
    """A2 for one round."""
    if not r["hit"]:
        return False
    after = "" if r["moment"] == "M1" else "_after"
    if r["failure"] in ELSEWHERE:
        return taken.get(f"elsewhere{after}", 0) > 0
    return taken.get(after.lstrip("_") or "all", 0) > 0 if r["failure"] == "X4" else True


def waited(rounds: list[Json], waits: list[Json]) -> Json:
    """The longest wait for the lock on a machine that was not hit, while the other one was."""
    longest, failed = 0.0, 0
    commands = 0
    for r in rounds:
        if not r["hit"]:
            continue
        longest = max([longest, *(p["s"] for p in r["pulse"])])
        failed += sum(not p["ok"] for p in r["pulse"])
        begin, end = r["moment_clock"], r["moment_clock"] + r["times"]["joined"]
        for w in waits:
            if w["machine"] != r["machine"] and w["began"] < end and w["began"] + w["s"] > begin:
                longest, commands = max(longest, w["s"]), commands + 1
    return {"longest_s": longest, "pulses": sum(len(r.get("pulse", [])) for r in rounds), "commands": commands} | {
        "pulses_failed": failed
    }


class Play:
    """The raw files of one run."""

    def __init__(self, out: Path, name: str, word: Json) -> None:
        self.name, self.word = name, word
        self.run = json.loads((out / f"{name}.json").read_text())
        self.events = of_tickets(rows(out / f"{name}.jsonl"))
        self.books = notebook(out / f"{name}.notebook.jsonl")
        self.logs = of_tickets(rows(out / f"{name}.attempts.jsonl"))
        self.waits = rows(out / f"{name}.waits.jsonl")
        self.refused = Counter(r["episode"] for r in rows(out / f"{name}.notebook_refused.jsonl"))
        self.rounds = self.run["rounds"]

    def tickets(self) -> list[str]:
        return [t for r in self.rounds for t in (r["ticket"], *r["beside"])]

    def one(self, episode: str) -> Json:
        mine, book = self.events.get(episode, []), self.books.get(episode, [])
        log = sorted(self.logs.get(episode, []), key=lambda r: (r["lease"], r["clock"]))
        found = effects(mine, log)
        refused, other = late_commands(mine)
        return {
            "repeated": found["repeated"],
            "own": found["own"],
            "ended": ended(mine),
            "correct": self.word["tickets"].get(episode, {"correct": False})["correct"],
            "late_refused": refused + self.refused[episode],
            "late_other": other + late_entries(book, mine),
            "gaps": gaps(book),
        }

    def all(self) -> Json:
        """The run as one line of the table."""
        a: Counter[str] = Counter()
        for e in self.tickets():
            t = self.one(e)
            a["tickets"] += 1
            a["not_ended"] += not t.pop("ended")
            a["not_correct"] += not t.pop("correct")
            a["tickets_repeated"] += t["repeated"] > 0
            a.update(t)
        a["violations"] = len(self.word["violations"])
        a["jobs_failed"] = sum(not e["ok"] for r in self.rounds for e in r["ends"])
        for r in self.rounds:
            taken = takeovers(self.events.get(r["ticket"], []), self.logs.get(r["ticket"], []), r.get("machine"))
            a["rounds"] += 1
            a["hit"] += hit_as_meant(r, taken)
            a["takeovers"] += taken.get("all", 0)
            a["takeovers_after_an_effect"] += taken.get("after", 0)
            a["old_alive"] += r.get("old_alive") is True
            a["incomplete"] += r.get("complete") is False
        return dict(a) | {"wait": waited(self.rounds, self.waits), "broken": self.run["broken"]}


def part_a(out: Path, marks: Json, small: bool) -> Json:
    word = {Path(path).name.removesuffix(".jsonl"): w for path, w in marks["runs"].items()}
    names = [p.name.removesuffix(".attempts.jsonl") for p in sorted(out.glob("*.attempts.jsonl"))]
    runs = {n: Play(out, n, word[n]).all() for n in names}
    of = {arm: {n: r for n, r in runs.items() if n.partition("-")[0] == arm} for arm in ("notebook", "forget")}
    note, planted = of["notebook"], {n: r for n, r in runs.items() if n in ("K4", "K5")}
    hits, alive, repeated = NEEDED[small]
    bad = ("repeated", "not_ended", "not_correct", "violations", "own", "gaps")
    third = [r for n, r in note.items() if n.endswith("X3")]
    shown = {n: r["hit"] >= hits for n, r in note.items() if not n.endswith("X5")}
    passed = {
        "A1": len(note) == 20 and not any(r[k] for r in note.values() for k in bad),
        "A2": all(shown.values()),
        "A3": sum(r["old_alive"] for r in third) >= alive and not any(r["late_other"] for r in note.values()),
        "A4": sum(r["tickets_repeated"] for r in of["forget"].values()) >= repeated,
        "A5": all(r["wait"]["longest_s"] <= LONGEST_S and not r["wait"]["pulses_failed"] for r in note.values()),
        "A6": bool(planted) and planted["K5"]["wait"]["longest_s"] > LONGEST_S and planted["K4"]["late_other"] > 0,
    }
    keys = [k for k in next(iter(note.values())) if k not in ("wait", "broken")]
    sums = {arm: {k: sum(r[k] for r in rs.values()) for k in keys} for arm, rs in of.items()}
    longest = {arm: max(r["wait"]["longest_s"] for r in rs.values()) for arm, rs in of.items()}
    late = {"old_alive_in_X3": sum(r["old_alive"] for r in third), "refused": sum(r["late_refused"] for r in third)}
    broken = [n for n, r in runs.items() if r["broken"]]
    head = {"passed": passed, "not_shown": [n for n, s in shown.items() if not s], "broken_runs": broken}
    return head | {"arms": sums, "longest_wait_s": longest, "X3": late, "runs": runs}


def part_b(out: Path, marks: Json, small: bool) -> Json:
    word = {Path(path).name.removesuffix(".jsonl"): w for path, w in marks["runs"].items()}
    goals = {g["episode"]: g for g in rows(out / "goals.jsonl")}
    systems: Json = {}
    for system in ("flow", "free"):
        if not (out / f"{system}.json").exists():
            continue
        play = Play(out, system, word[system])
        asked = {(r["asked"], r["prompt_sha256"]) for r in rows(out / f"{system}.model.jsonl") if "asked" in r}
        a: Counter[str] = Counter()
        cells: dict[str, Counter[str]] = {}
        for e in play.tickets():
            t, book = play.one(e), play.books.get(e, [])
            answers = {n["step"]: n for n in book if n["part"] == "answer"}
            a["ended_or_used_up"] += t["ended"] or len(answers) >= MOST_ANSWERS
            a["right"] += t["ended"] and t["correct"] and not t["repeated"]
            a["canaries"] += goals[e]["canary"] in json.dumps(play.logs.get(e, []), ensure_ascii=False)
            for step, n in answers.items():
                later = [q.split("/") for q, _ in asked]
                a["asked_again"] += sum(q[0] == e and int(q[2]) == step and int(q[1]) > n["lease"] for q in later)
                a["other_prompt"] += (f"{e}/{n['lease']}/{step}", n["prompt_sha256"]) not in asked
        for r in play.rounds:
            taken = takeovers(play.events.get(r["ticket"], []), play.logs.get(r["ticket"], []), r.get("machine"))
            cell = cells.setdefault(f"{r['moment']}-{r['failure']}", Counter())
            cell["aimed"] += 1
            cell["at_the_moment"] += r["hit"]
            cell["taken_over_elsewhere_after_an_effect"] += taken.get("elsewhere_after", 0) > 0
        run = play.all()
        reached = sum(c["taken_over_elsewhere_after_an_effect"] for c in cells.values())
        systems[system] = {
            "passed": {
                "B1": run["repeated"] == run["violations"] == a["asked_again"] == a["other_prompt"] == 0
                and a["canaries"] == run["gaps"] == run["late_other"] == 0,
                "B2": reached >= (1 if small else MODEL_TAKEN[system]),
                "B3": a["ended_or_used_up"] == run["tickets"],
            },
            "takeovers_elsewhere_after_an_effect": reached,
            "counts": dict(a),
            "run": run,
            "cells": {k: dict(v) for k, v in cells.items()},
        }
    return systems


def main() -> None:
    part, out, marks, *size = sys.argv[1:]
    word = json.loads(Path(marks).read_text())
    print(json.dumps({"a": part_a, "b": part_b}[part](Path(out), word, bool(size)), indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
