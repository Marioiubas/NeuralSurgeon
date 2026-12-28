"""CKP-1: `check` names the newest checkpoint that is safe to go back to, from one run alone.

It asks two questions.
1. Is there a break in this run's own course? Some signs are exact: Adam's memory follows from
   the recorded gradients, its step count from the steps, the learning rate from the plan. The
   others are limits: how far Adam can move a weight, sudden jumps in the record, units that
   suddenly always say the same, a loss that rises.
2. If so: is the damage that is left worse than the steps that going back throws away?
"""

from __future__ import annotations

import itertools
import math

from ckp1_exam import examine
from ckp1_world import planned_lr

# Set on practice worlds (six known kinds, healthy runs). "Limits": beyond this it is a break.
LIMITS = {
    "memory": 0.02,  # Adam's squares against what the recorded gradients give, log10
    "momentum": 0.02,  # Adam's average against the most the recorded gradients allow, log10
    "steps": 0.5,
    "plan": 0.001,  # learning rate against the plan, relative
    "farthest": 4.0,  # the largest change of a weight in 100 steps, in learning rates per step
    "inputs": 7.0,  # jumps in the record, in spreads of the hundred steps before
    "loss jump": 9.0,
    "gradient jump": 11.0,
    "flat": 0.06,  # share of units of a layer that stopped saying anything
    "variety": 0.15,  # log10
    "rise": 0.25,  # rise of the loss on the examples, relative
}
# What damage that is left costs, in steps.
SLOW, FLAT, VARIETY, BEHIND, FALLING_PLAN, MOST = 2000.0, 2500.0, 2500.0, 0.75, 1.6, 2500.0
MARGIN = 1.0  # go back if the damage costs more than this many times the steps thrown away


def jumps(record: list, column: int, a: int, b: int) -> float:
    """The largest jump between steps a and b, in spreads of the hundred steps before it."""
    most = 0.0
    for s in range(a, b):
        before = [z[column] for z in record[s - 100 : s]]
        if not math.isfinite(record[s][column]):
            return 1e9
        if not all(map(math.isfinite, before)):
            continue
        mean = sum(before) / 100
        spread = (sum((v - mean) ** 2 for v in before) / 100) ** 0.5
        most = max(most, abs(record[s][column] - mean) / (spread + 1e-9))
    return most


def signs(view, a: int, b: int, old: dict, new: dict) -> dict:
    """How the run went from checkpoint a to checkpoint b."""
    record, rows = view.record, view.record[a:b]
    squares, average = old["total_v"], math.sqrt(old["total_m"])
    for z in rows:
        g = z[1] if math.isfinite(z[1]) else 1e15
        squares, average = 0.999 * squares + 0.001 * g * g, 0.9 * average + 0.1 * g
    lr = sum(z[2] for z in rows)
    pairs = range(sum(k.startswith("weight") for k in new))
    hidden = range(sum(k.startswith("flat") for k in new))
    return {
        "memory": abs(math.log10(max(new["total_v"], 1e-30) / max(squares, 1e-30))),
        "momentum": math.log10(max(math.sqrt(new["total_m"]), 1e-30) / max(average, 1e-30)),
        "steps": abs(new["steps"] - old["steps"] - (b - a)),
        "plan": max(abs(z[2] / planned_lr(view.settings, s) - 1) for s, z in enumerate(rows, a)),
        "farthest": max(new[f"farthest{i}"] for i in pairs) / lr if new["finite"] else 1e9,
        "inputs": max(jumps(record, 3, a, b), jumps(record, 4, a, b)),
        "loss jump": jumps(record, 0, a, b),
        "gradient jump": jumps(record, 1, a, b),
        "flat": max(new[f"flat{i}"] - old[f"flat{i}"] for i in hidden),
        "variety": max(old[f"variety{i}"] - new[f"variety{i}"] for i in hidden),
        "rise": new["loss"] / max(old["loss"], 1e-9) - 1,
    }


def damage(view, clean: int, exams: dict) -> tuple[float, dict]:
    """What the damage that is left in the newest checkpoint will cost, in steps."""
    old, new, last = exams[clean], exams[max(exams)], max(exams)
    hidden = range(sum(k.startswith("flat") for k in new))
    first = min(exams)
    # How fast the loss was falling before the break, for each step; at least a little.
    speed = (exams[first]["loss"] - old["loss"]) / (clean - first) if clean > first else 0.0
    speed = max(speed * (clean - 300) / last, old["loss"] * 1e-5)
    expected = old["loss"] - speed * (last - clean)
    parts = {
        "slow": SLOW * max(0.0, new["slow"] - old["slow"] - 0.05),
        "flat": FLAT * max(0.0, *(new[f"flat{i}"] - old[f"flat{i}"] for i in hidden)),
        "variety": VARIETY * max(0.0, *(old[f"variety{i}"] - new[f"variety{i}"] - 0.03 for i in hidden)),
        "behind": BEHIND * max(0.0, min(MOST, (new["loss"] - expected) / speed)),
    }
    total = sum(parts.values()) if new["finite"] else MOST
    if view.settings["plan"] != "constant":
        total *= FALLING_PLAN
    return min(MOST, total), {k: round(v) for k, v in parts.items()}


def check(view) -> tuple[int, dict]:
    held = sorted(view.held)
    exams = {c: examine(view.held[c], view.settings, view.exam, view.held.get(c - 100)) for c in held}
    return judge(view, exams)


def judge(view, exams: dict) -> tuple[int, dict]:
    held, breaks = sorted(exams), {}
    for a, b in itertools.pairwise(held):
        found = {k: round(v, 3) for k, v in signs(view, a, b, exams[a], exams[b]).items() if v > LIMITS[k]}
        if found:
            breaks[b] = found
    if not breaks:
        return held[-1], {}
    # The clearest break; if the hundred steps before it are odd too, the fault began there.
    b = max(breaks, key=lambda c: max(v / LIMITS[k] for k, v in breaks[c].items()))
    while b - 100 in breaks:
        b -= 100
    clean = b - 100
    cost, parts = damage(view, clean, exams)
    notes = {"breaks": breaks, "clean": clean, "damage": round(cost), "parts": parts}
    return (clean if cost > MARGIN * (held[-1] - clean) else held[-1]), notes
