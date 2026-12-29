"""What breaks in the runs of part C of `B6B_REGISTRATION.md`, and in which order. Everything follows from the seed."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from typing import Any

Json = dict[str, Any]
WORKERS = 3
KINDS = ("worker-killed", "machine-killed", "machine-frozen", "database-killed", "model-killed")  # F1 F2 F3 F6 F7
#: Tickets, runs, faults in a run, seconds from the end of one fault to the next, seconds to wait for a good moment.
PLAN: dict[str, tuple[int, int, int, float, float]] = {"flow": (120, 3, 12, 10.0, 45.0), "free": (30, 1, 8, 60.0, 60.0)}


def schedule(seed: int, system: str, run: int) -> list[Json]:
    """Each kind equally often as far as possible. `pause_s` counts from the end of the fault before."""
    _, _, times, gap, _ = PLAN[system]
    rng = random.Random(f"b6b/faults/{seed}/{system}/{run}")
    kinds = list(KINDS) * (times // len(KINDS)) + rng.sample(KINDS, times % len(KINDS))
    rng.shuffle(kinds)
    out = []
    for kind in kinds:
        row: Json = {"fault": kind, "pause_s": round(gap * (0.5 + rng.random()), 2)}
        if kind.startswith(("worker", "machine")):
            row["worker"] = rng.randrange(WORKERS)
        out.append(row)
    return out


def names() -> list[str]:
    return [f"{s}-{n}" for s, plan in PLAN.items() for n in range(plan[1])]


def digests(seed: int) -> Json:
    def one(name: str) -> str:
        system, n = name.split("-")
        return hashlib.sha256(json.dumps(schedule(seed, system, int(n))).encode()).hexdigest()

    return {n: one(n) for n in names()}


if __name__ == "__main__":
    print(json.dumps(digests(int(sys.argv[1])), indent=1))
