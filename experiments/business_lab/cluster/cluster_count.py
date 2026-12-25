"""Counts part A of `B6_REGISTRATION.md` from the raw logs.

    python cluster_count.py DIR [JUDGE.json]

The duplicates come from the raw lines alone. Nothing here uses the engine or the evaluator; their word (`bizlab judge`,
criteria C3 and C4) is read from a file and kept apart. With DIR alone it says which conditions need more runs.
"""

from __future__ import annotations

import gzip
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cluster_faults as faults

Json = dict[str, Any]
HITS, LATE = 20, 10  # C5, C6
CLOSE_S = 1.0  # H2


def log(where: Path, name: str) -> list[Json]:
    path = where / f"{name}.jsonl"
    text = path.read_text() if path.exists() else gzip.decompress((where / f"{name}.jsonl.gz").read_bytes()).decode()
    return [json.loads(line) for line in text.splitlines()]


def count(events: list[Json], tickets: list[str]) -> Json:
    """What one log says about repeated effects, lost tickets and attempts that took over."""
    keys: Counter[str] = Counter()
    first, decided, effect, end = Counter(), Counter(), Counter(), Counter()
    given: Counter[tuple[str, int]] = Counter()  # commands of each attempt that had an answer
    takeovers = takeovers_after_command = late = 0
    for e in events:
        kind, p, ticket = e["type"], e["payload"], e["ticket"]
        if e["command_key"] is not None and e["cause"] is None:
            keys[e["command_key"]] += 1
        if kind == "message_posted" and p["from"] == "customer" and p["kind"] == "message":
            first[ticket] += 1
        elif kind == "approval_decided":
            decided[p["approval"]] += 1
        elif kind == "return_opened" or (kind == "order_placed" and p["origin"] == "reorder"):
            effect[ticket] += 1
        elif kind in ("ticket_closed", "ticket_escalated"):
            end[ticket] += 1
        elif kind == "lease_taken" and p["lease"] > 1:
            # The first attempt writes the customer's message together with its lease, so there is always something.
            takeovers += 1
            takeovers_after_command += any(given[ticket, n] for n in range(1, p["lease"]))
        elif kind == "command_refused" and p["code"] == "stale-lease":
            late += 1
        if (
            e["lease"] is not None
            and e["cause"] is None
            and not (kind == "command_refused" and p["code"] == "stale-lease")
        ):
            given[ticket, e["lease"]] += 1

    def twice(c: Counter[str]) -> list[str]:
        return sorted(k for k, n in c.items() if n > 1)

    duplicates = {"key": twice(keys), "first": twice(first), "decision": twice(decided), "effect": twice(effect)}
    duplicates["end"] = twice(end)
    return {
        "duplicates": sum(map(len, duplicates.values())),
        "duplicate": {k: v for k, v in duplicates.items() if v},
        "no_message": sum(first[t] == 0 for t in tickets),
        "unfinished": sum(end[t] == 0 for t in tickets),
        "hits": takeovers,
        "hits_after_a_command": takeovers_after_command,
        "late_refused": late,
        "attempts": len(tickets) + takeovers,
    }


def same_faults(row: Json) -> Json:
    """H2: the faults carried out against the list."""
    planned, done = row["planned"], row["faults"]
    apart = [round(abs(p["at_s"] - d["done_s"]), 2) for p, d in zip(planned, done)]
    same = all((p["fault"], p.get("worker")) == (d["fault"], d.get("worker")) for p, d in zip(planned, done))
    return {
        "planned": len(planned),
        "done": len(done),
        "same": same and len(done) == len(planned) and not row["fault_failures"],
        "seconds_apart_max": max(apart, default=None),
        "in_time": all(a <= CLOSE_S for a in apart),
    }


def takeover_seconds(row: Json, tickets: list[str]) -> list[float]:
    """From a fault that hit a ticket to its next lease."""
    out = []
    for f in row["faults"]:
        for i in f.get("tickets", []):
            later = [s for t, n, s in row["leases"] if t == tickets[i] and n > 1 and s >= f["done_s"]]
            out += [round(min(later) - f["done_s"], 2)] if later else []
    return out


def runs(where: Path) -> dict[str, Json]:
    names = [p.stem for p in where.glob("*.json") if p.stem[:1] in "FK" and p.stem[1:2].isdigit()]
    tickets = [json.loads(line)["ticket"] for line in (where / "goals.jsonl").read_text().splitlines()]
    out = {}
    for name in sorted(names):
        row = json.loads((where / f"{name}.json").read_text())
        end = row["end"]
        out[name] = count(log(where, name), tickets) | {
            "state": end.get("state", "none"),
            "job_ok": bool(end.get("ok")) and end.get("durable") is True and not end.get("error"),
            "seconds": end.get("seconds"),
            "faults": same_faults(row),
            "takeover_s": takeover_seconds(row, tickets),
            "tasks_left": row["tasks_left"],
            "database_bytes": row["database_bytes"],
        }
    return out


def by_condition(table: dict[str, Json], what: str) -> dict[str, int]:
    out = dict.fromkeys(faults.CONDITIONS, 0)
    for name, row in table.items():
        control, condition, _ = faults.parts(name)
        out[condition] += 0 if control else row[what]
    return out


def more(table: dict[str, Json]) -> list[str]:
    """The conditions that get further runs, decided by the number of hits alone (section 4)."""
    hits, late = by_condition(table, "hits"), by_condition(table, "late_refused")
    want = {c for c in faults.CONDITIONS if c != "F0" and hits[c] < HITS}
    if late["F1"] + late["F3"] < LATE:
        want |= {"F1", "F3"}
    return sorted(want)


def more_k1(table: dict[str, Json]) -> bool:
    """Whether K1 gets its further runs (`B6_FREEZE.md`, addition 1)."""
    return not any(r["duplicates"] for n, r in table.items() if faults.parts(n)[0] == "K1")


def criteria(table: dict[str, Json], judged: Json) -> Json:
    real = {n: r for n, r in table.items() if not faults.parts(n)[0]}
    word = {Path(p).name.split(".")[0]: v for p, v in judged["runs"].items()}
    controls = {k: [n for n in table if faults.parts(n)[0] == k] for k in ("K1", "K2")}
    hits, late = by_condition(table, "hits"), by_condition(table, "late_refused")
    k1 = sum(table[n]["duplicates"] for n in controls["K1"])
    # Not the evaluator's "wrong": it rejects the old kind of refusal, and with it every ticket of the log.
    k2 = sum(table[n]["unfinished"] for n in controls["K2"])
    passed = {
        "C1": all(r["job_ok"] and r["unfinished"] == 0 for r in real.values()),
        "C2": all(r["duplicates"] == 0 and r["no_message"] == 0 for r in real.values()),
        "C3": all(word[n]["violations"] == 0 and not word[n]["wrong"] for n in real),
        "C4": all(word[n]["calm_run_equal"] is True for n in real),
        "C5": all(n >= HITS for c, n in hits.items() if c != "F0"),
        "C6": late["F1"] + late["F3"] >= LATE,
        "C7": k1 >= 1 and k2 >= 1,
    }
    waits = [s for r in real.values() for s in r["takeover_s"]]
    return {
        "registered_size": set(faults.names()) <= set(table) and judged["tickets"] == 120,
        "passed": passed,
        "hits": hits,
        "hits_after_a_command": by_condition(table, "hits_after_a_command"),
        "late_refused": late,
        "controls": {
            "K1_duplicates": k1,
            "K1_duplicates_first_four_runs": sum(
                table[n]["duplicates"] for n in controls["K1"] if n not in faults.MORE_K1
            ),
            "K2_tickets_unfinished": k2,
        },
        "failed_runs": sorted(n for n, r in real.items() if not r["job_ok"] or r["unfinished"] or r["duplicates"]),
        "H2": all(r["faults"]["same"] and r["faults"]["in_time"] for r in real.values()),
        "seconds_median": {
            c: statistics.median(r["seconds"] for n, r in real.items() if n.startswith(c)) for c in faults.CONDITIONS
        },
        "takeover_s": {"n": len(waits), "median": statistics.median(waits), "max": max(waits)} if waits else None,
    }


def main() -> None:
    where = Path(sys.argv[1])
    table = runs(where)
    if len(sys.argv) == 2:
        print(
            json.dumps(
                {"runs": len(table), "more": faults.names(more(table)) + (faults.MORE_K1 if more_k1(table) else [])}
            )
        )
        return
    out = criteria(table, json.loads(Path(sys.argv[2]).read_text())) | {"runs": table}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
