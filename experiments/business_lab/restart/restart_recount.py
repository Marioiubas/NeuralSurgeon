"""Counts `B6B_REGISTRATION.md` a second time, from the event logs alone and in another way than `restart_count.py`.

    python restart_recount.py a|b|c OUT REPORT

It knows an attempt only by its lease. An effect repeats another one if its own attempt had none before. For
`notebook` an attempt also knows what the ones before it did, so there every second effect is printed and none is
allowed. Right is what the goal says: one effect with the wanted lines and "done", or none and "refused" or handed on.
The end of the output says whether REPORT has the same numbers.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

Json = dict[str, Any]
Tickets = dict[str, list[Json]]


def tickets(*files: Path) -> Tickets:
    out: Tickets = defaultdict(list)
    for file in files:
        with file.open() as f:
            for line in f:
                e = json.loads(line)
                out[e["ticket"]].append(e)
    return out


def effect(e: Json) -> tuple[Any, ...] | None:
    """What was carried out, in the words of a goal."""
    p = e["payload"]
    if e["type"] == "return_opened":
        action = "exchange" if p["new_sku"] else "return"
        return action, p["order"], p["line"], p["qty"], p["new_sku"], p["reason"]
    if e["type"] == "order_placed" and p["origin"] == "reorder":
        lines = p["lines"]
        return "reorder", p["origin_ref"], len(lines), lines[0]["qty"], None, None  # the new order counts lines anew
    return None


def one(events: list[Json], goal: Json) -> Json:
    done = [(e["lease"], effect(e)) for e in events if effect(e)]
    repeated = sum(n > 0 and all(lease != other for other, _ in done[:n]) for n, (lease, _) in enumerate(done))
    ends = [e for e in events if e["type"] in ("ticket_closed", "ticket_escalated")]
    end = ends[0]["payload"].get("resolution", "handed on") if len(ends) == 1 else None
    line = 1 if goal["action"] == "reorder" else goal["line"]
    wants = (goal["action"], goal["order"], line, goal["qty"], goal.get("new_sku"), goal.get("reason"))
    return {
        "second": max(0, len(done) - 1),
        "repeated": repeated,
        "ended": end is not None,
        "as_wanted": end == "done" and [w for _, w in done] == [wants],
        "nothing_done": not done and end is not None and end != "done",
        "leases": sum(e["type"] == "lease_taken" for e in events),
        "late": sum(e["type"] == "command_refused" and e["payload"]["code"] == "stale-lease" for e in events),
    }


def look(files: list[Path], goals: list[Json]) -> dict[str, Json]:
    logs = tickets(*files)
    return {g["episode"]: one(logs[g["ticket"]], g) for g in goals if g["ticket"] in logs}


def total(rows: dict[str, Json]) -> Json:
    keys = ("second", "repeated", "ended", "late")
    return {k: sum(r[k] for r in rows.values()) for k in keys} | {
        "tickets": len(rows),
        "tickets_repeated": sum(r["repeated"] > 0 for r in rows.values()),
    }


def goals_of(folder: Path) -> list[Json]:
    return [json.loads(line) for line in (folder / "goals.jsonl").read_text().splitlines()]


def part_a(out: Path, report: Json) -> tuple[Json, list[bool]]:
    goals, found, same = goals_of(out), {}, []
    for arm in ("calm", "notebook", "forget", "K3", "K4"):
        rows = [look([p], goals) for p in sorted(out.glob(f"{arm}-*.jsonl")) if p.name.count(".") == 1]
        merged = {f"{n}/{e}": r for n, run in enumerate(rows) for e, r in run.items()}
        found[arm] = total(merged)
        theirs = report["arms"][arm]
        same.append(found[arm]["late"] == theirs["late_commands_refused"])
        same.append(found[arm]["tickets"] - found[arm]["ended"] == theirs["not_ended"])
        if arm in ("notebook", "calm"):
            same.append(found[arm]["second"] == theirs["repeated_effects"] + theirs["own_second_effects"])
        if arm == "forget":
            same.append(found[arm]["repeated"] == theirs["repeated_effects"])
    return found, same


def part_b(out: Path, report: Json) -> tuple[Json, list[bool]]:
    goals, found, same = goals_of(out), {}, []
    for system in ("flow", "free"):
        for arm in ("calm", "forget", "notebook"):
            files = [p for p in sorted(out.glob(f"{system}-{arm}-*.jsonl")) if p.name.count(".") == 1]
            if not files:
                continue
            rows = look(files, goals)
            theirs = report[system]["tickets"][arm]
            odd = [e for e, r in rows.items() if r["as_wanted"] and not (theirs[e]["right"] or r["repeated"])]
            found[f"{system} {arm}"] = total(rows) | {"as_wanted_but_not_scored_right": odd}
            same.append(rows.keys() == theirs.keys())
            for e, r in rows.items():
                t = theirs[e]
                same.append(r["second"] == t["repeated"] + t["own"] and r["ended"] == t["ended"])
                if arm == "forget":
                    same.append(r["repeated"] == t["repeated"])
                # Right is one of two things, and which one the evaluator wants does not stand in the logs.
                same.append(not t["right"] or r["as_wanted"] or r["nothing_done"])
    return found, same


def part_c(out: Path, report: Json) -> tuple[Json, list[bool]]:
    found, same = {}, []
    for system in ("flow", "free"):
        for file in sorted((out / system).glob(f"{system}-[0-9].jsonl")):
            rows = look([file], goals_of(out / system))
            found[file.stem] = total(rows)
            theirs = report[system]["runs"][file.stem]["counts"]
            same.append(found[file.stem]["second"] == theirs["repeated_effects"] + theirs["own_second_effects"])
            same.append(found[file.stem]["ended"] == theirs["ended"])
            same.append(found[file.stem]["late"] == theirs["late_commands_refused"])
            same.append(sum(r["leases"] - 1 for r in rows.values()) == theirs["taken_over"])
    return found, same


def main() -> None:
    part, out, report = sys.argv[1], Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text())
    found, same = {"a": part_a, "b": part_b, "c": part_c}[part](out, report)
    odd = sum(s is not True for s in same)
    print(json.dumps({"counted": found, "comparisons": len(same), "different": odd}, indent=1))
    raise SystemExit(bool(odd))


if __name__ == "__main__":
    main()
