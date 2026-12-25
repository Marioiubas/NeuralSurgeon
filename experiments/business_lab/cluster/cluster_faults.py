"""What breaks in a run of part A of `B6_REGISTRATION.md`, and when. Everything follows from the seed."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from typing import Any

Json = dict[str, Any]

WORKERS = 3
BACK_S = 5.0  # until a killed worker or coordinator is started again
#: Condition: what happens, how often in a run, the seconds from one fault to the next, and how far chance moves each.
CONDITIONS: dict[str, tuple[str, int, float, float]] = {
    "F0": ("nothing", 0, 0.0, 0.0),
    "F1": ("worker-killed", 8, 5.5, 0.4),
    "F2": ("machine-killed", 8, 5.5, 0.4),
    "F3": ("machine-frozen", 4, 11.0, 2.0),
    "F4": ("coordinator-killed", 4, 12.0, 2.5),
    "F5": ("connections-cut", 4, 8.0, 2.5),
    "F6": ("database-killed", 4, 8.0, 2.5),
}
RUNS = 5
MORE = 5  # at most so many further runs for a condition with too few hits
#: Further runs of K1 if its first four show no duplicate (`B6_FREEZE.md`, addition 1).
MORE_K1 = [f"K1-F1-{n}" for n in range(2, 6)]
CONTROLS = [(control, condition, n) for control in ("K1", "K2") for condition in ("F1", "F3") for n in range(2)]


def schedule(seed: int, condition: str, run: int) -> list[Json]:
    """`at_s` counts from the submission. What was killed is back before the next fault."""
    fault, times, gap, chance = CONDITIONS[condition]
    rng = random.Random(f"b6/faults/{seed}/{condition}/{run}")
    # A freeze lasts about 20 s and the next one starts before that, so the machines take turns.
    turns = rng.sample(range(WORKERS), WORKERS)
    out: list[Json] = []
    for i in range(times):
        row: Json = {"at_s": round(1.0 + i * gap + rng.random() * chance, 2), "fault": fault}
        if condition in ("F1", "F2"):
            row["worker"] = rng.randrange(WORKERS)
        elif condition == "F3":
            row["worker"] = turns[i % WORKERS]
        out.append(row)
    return out


def names(more: list[str] | None = None) -> list[str]:
    """Every registered run, the controls last, or the further runs of the conditions in `more`."""
    if more is not None:
        return [f"{c}-{n}" for c in more for n in range(RUNS, RUNS + MORE)]
    return [f"{c}-{n}" for c in CONDITIONS for n in range(RUNS)] + [f"{k}-{c}-{n}" for k, c, n in CONTROLS]


def parts(name: str) -> tuple[str | None, str, int]:
    *control, condition, n = name.split("-")
    return (control[0] if control else None), condition, int(n)


def digests(seed: int) -> Json:
    """The digest of each list of faults, for the commit before the run."""
    return {
        n: hashlib.sha256(json.dumps(schedule(seed, *parts(n)[1:])).encode()).hexdigest()
        for n in [*names(), *names([c for c in CONDITIONS if c != "F0"]), *MORE_K1]
    }


if __name__ == "__main__":
    print(json.dumps(digests(int(sys.argv[1])), indent=1))
