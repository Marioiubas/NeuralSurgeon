"""Which ticket meets which failure at which moment (`B6C_REGISTRATION.md`). Everything follows from the seed.

    python cut_plan.py a|b PREPARED SEED [small] > plan.json

PREPARED is a folder of `restart_b.py prepare`: the open tickets, on which of them a perfect reader has an effect,
and on which the rules of the shop allow a second one.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

Json = dict[str, Any]
MOMENTS = ("M1", "M2", "M3", "M4")
FAILURES = ("X1", "X2", "X3", "X4", "X5")
AIMED = 12  # tickets in a cell of `notebook`
FORGET = 4  # and in one of `forget`
#: Planted faults: the cells in which they play, one ticket each.
CONTROLS = {
    "K4": (("M3", "X3"), ("M4", "X3"), ("M3", "X3"), ("M4", "X3")),
    "K5": (("M1", "X1"), ("M1", "X2"), ("M1", "X1"), ("M1", "X2")),
}
MODEL_CELLS = [(m, x) for m in MOMENTS[1:] for x in FAILURES[:3]]
MODEL_AIMED = {"flow": 54, "free": 18}
MODEL_TICKETS = {"flow": 120, "free": 30}
SYSTEMS = ("flow", "free")


def shuffled(names: list[str], *salt: Any) -> list[str]:
    def rank(name: str) -> str:
        return hashlib.sha256("/".join(map(str, ("b6c", *salt, name))).encode()).hexdigest()

    return sorted(names, key=rank)


def rounds(cells: list[tuple[str, str]], tickets: list[str], beside: list[str]) -> list[Json]:
    """One round for each cell in the list. The other tickets are dealt out one by one."""
    out: list[Json] = [{"ticket": t, "moment": m, "failure": x} for t, (m, x) in zip(tickets, cells, strict=True)]
    for n, r in enumerate(out):
        r["beside"] = beside[n :: len(out)]
    return out


def part_a(choice: Json, episodes: list[str], seed: int, small: bool) -> Json:
    """Every cell of `notebook` is a run, then `forget`, then the planted faults."""
    aimed, forget = (1, 1) if small else (AIMED, FORGET)
    cells = [(m, x) for m in MOMENTS for x in FAILURES]
    danger = [(m, x) for m, x in cells if m != "M1" and x != "X5"]
    # `forget` can only show a second effect where the rules allow one, so it gets such tickets first.
    second = shuffled(choice["possible"], seed, "forget")
    bad = second[: forget * len(danger)]
    if len(bad) < forget * len(danger):
        raise SystemExit("too few tickets that allow a second effect")
    left = [e for e in shuffled(choice["effect_wanted"], seed, "aimed") if e not in bad]
    number = aimed * len(cells)
    planted = sum(map(len, CONTROLS.values()))
    if len(left) < number + planted:
        raise SystemExit(f"{len(left)} tickets with an effect, {number + planted} needed")
    good, control = left[:number], left[number : number + planted]
    used = {*bad, *good, *control}
    beside = shuffled([e for e in episodes if e not in used], seed, "beside")
    all_rounds = rounds([c for c in cells for _ in range(aimed)], good, [])
    order = random.Random(f"b6c/beside/{seed}").sample(range(number), number)
    for n, e in enumerate(beside):
        all_rounds[order[n % number]]["beside"].append(e)
    plan = {f"notebook-{m}-{x}": all_rounds[n * aimed : (n + 1) * aimed] for n, (m, x) in enumerate(cells)}
    for n, (m, x) in enumerate(danger):
        plan[f"forget-{m}-{x}"] = rounds([(m, x)] * forget, bad[n * forget : (n + 1) * forget], [])
    for name, where in CONTROLS.items():
        plan[name] = rounds(list(where), [control.pop() for _ in where], [])
    return plan


def part_b(choice: Json, episodes: list[str], seed: int, small: bool) -> Json:
    plan = {}
    for system in SYSTEMS:
        number = len(MODEL_CELLS) if small else MODEL_AIMED[system]
        if system == "free":
            mine = choice["free"]
            aimed = shuffled([e for e in mine if e in choice["possible"]], seed, "free")[:number]
        else:
            mine, aimed = episodes, shuffled(choice["effect_wanted"], seed, "flow")[:number]
        cells = [MODEL_CELLS[n % len(MODEL_CELLS)] for n in range(len(aimed))]
        beside = shuffled([e for e in mine if e not in aimed], seed, system, "beside")
        plan[system] = rounds(cells, aimed, beside[: 0 if small else MODEL_TICKETS[system] - len(aimed)])
    return plan


def main() -> None:
    part, prepared, seed, *size = sys.argv[1:]
    folder = Path(prepared)
    episodes = [json.loads(line)["episode"] for line in (folder / "goals.jsonl").read_text().splitlines()]
    choice = json.loads((folder / "choice.json").read_text())
    make = {"a": part_a, "b": part_b}[part]
    print(json.dumps(make(choice, episodes, int(seed), bool(size)), indent=1))


if __name__ == "__main__":
    main()
