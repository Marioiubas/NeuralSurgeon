"""Counts `B6C_REGISTRATION.md` a second time, from the event logs and the list of rounds alone.

    python cut_recount.py a|b OUT REPORT

An effect repeats another one if its own attempt had none before; for the arms with the notebook every second effect is
counted, whatever its attempt knew. A takeover is a lease after the first. Says whether REPORT has the same numbers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "restart"))
from restart_recount import effect, goals_of, one, tickets

Json = dict[str, Any]


def look(out: Path, name: str, goals: dict[str, Json]) -> Json:
    logs = tickets(out / f"{name}.jsonl")
    rounds = json.loads((out / f"{name}.json").read_text())["rounds"]
    found = dict.fromkeys(("tickets", "second", "repeated", "not_ended", "leases", "late", "leases_after"), 0)
    for r in rounds:
        for episode in (r["ticket"], *r["beside"]):
            goal = goals[episode]
            events = logs.get(goal["ticket"], [])
            t = one(events, goal)
            found["tickets"] += 1
            found["not_ended"] += not t["ended"]
            for key in ("second", "repeated", "late"):
                found[key] += t[key]
            if episode == r["ticket"]:
                kinds = ["effect" if effect(e) else e["type"] for e in events]
                start = kinds.index("effect") if "effect" in kinds else len(kinds)
                found["leases"] += max(0, kinds.count("lease_taken") - 1)
                found["leases_after"] += kinds[start:].count("lease_taken")
    return found


def main() -> None:
    part, out, report = sys.argv[1], Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text())
    goals = {g["episode"]: g for g in goals_of(out)}
    theirs = report["runs"] if part == "a" else {system: r["run"] for system, r in report.items()}
    counted, different, comparisons = {}, [], 0
    for name, run in theirs.items():
        mine = counted[name] = look(out, name, goals)
        pairs = {
            "tickets": (mine["tickets"], run["tickets"]),
            "not_ended": (mine["not_ended"], run["not_ended"]),
            "takeovers": (mine["leases"], run["takeovers"]),
            "after_an_effect": (mine["leases_after"], run["takeovers_after_an_effect"]),
            "effects": (mine["repeated"], run["repeated"])
            if name.startswith("forget")
            else (mine["second"], run["repeated"] + run["own"]),
        }
        comparisons += len(pairs)
        different += [f"{name} {k}: {a} here, {b} there" for k, (a, b) in pairs.items() if a != b]
    print(json.dumps({"counted": counted, "comparisons": comparisons, "different": different}, indent=1))
    raise SystemExit(bool(different))


if __name__ == "__main__":
    main()
