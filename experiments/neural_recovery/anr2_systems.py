"""ANR-2: the systems that choose a response. Each gets a View (anr2.py) and nothing else.

    python anr2_systems.py reference OUT.json   # healthy practice runs, seeds 200 to 209

`doctor` examines the run now and its checkpoints, and compares them with healthy practice
runs. It answers three questions: is the run sick, is there a clean checkpoint, and if not,
what is damaged?
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from functools import cache
from pathlib import Path

from anr2_exam import WORST, examine

REFERENCE = Path(__file__).parents[2] / "benchmarks/neural_recovery/anr2/healthy.json"
STEPS = range(50, 1401, 50)
FAMILIES = ("loss", "silent", "weight", "largest", "bias", "size", "direction", "age")
# How far a healthy run may be from the average of the practice runs: this many times their
# spread, but at least the second number.
SPREADS = 6
AT_LEAST = {
    "loss": 0.03,
    "silent": 0.08,
    "weight": 0.03,
    "largest": 0.25,
    "bias": 0.25,
    "size": 0.6,
    "direction": 1.2,
    "age": 0.02,
}
MEMORY = {"size", "direction", "age"}


def family(key: str) -> str:
    return key.rstrip("0123")


@cache
def reference() -> dict:
    return json.loads(REFERENCE.read_text())


def usual(key: str, step: float) -> tuple[float, float]:
    """Average and tolerance of a healthy run at this step, between two examined steps."""
    r = reference()[key]
    at = min(max(step / 50 - 1, 0), len(STEPS) - 1)
    i = min(int(at), len(STEPS) - 2)
    mean = r["mean"][i] + (at - i) * (r["mean"][i + 1] - r["mean"][i])
    return mean, max(SPREADS * r["spread"], AT_LEAST[family(key)])


def odd(state: tuple, step: int, exam: tuple) -> dict:
    """What is unusual: measure -> how many tolerances too high (+) or too low (-)."""
    found = {}
    for key, v in examine(state, step, exam).items():
        mean, tolerance = usual(key, step)
        if family(key) == "loss" and v < mean:
            continue  # better than usual is not sick
        if abs(v - mean) > tolerance or abs(v) == WORST:
            found[key] = round((v - mean) / tolerance, 2)
    return found


def as_far_as(loss: float | None) -> float:
    """The step at which a healthy run has this loss."""
    means = reference()["loss"]["mean"]
    if loss is None or loss >= means[0]:
        return 0.0
    for i in range(1, len(means)):
        if loss >= means[i]:
            return STEPS[i] - 50 * (loss - means[i]) / max(means[i - 1] - means[i], 1e-9)
    return float(STEPS[-1])


def doctor(view) -> tuple[str, dict]:
    newest, oldest = max(view.held), min(view.held)
    now, before = odd(view.now, view.R, view.exam), odd(view.held[newest], newest, view.exam)
    notes: dict = {"now": now, "newest": before}
    if not before and (now or shaken(view, newest)):
        return "back-new", notes
    if not now:
        return "nothing", notes
    if not odd(view.held[oldest], oldest, view.exam):
        return "back-far", notes
    # Nothing clean to go back to. `reinit` costs a healthy network nothing, `repair` about 80 steps.
    if not all(bool(p.isfinite().all()) for p in view.now[0].values()):
        return "restart", notes
    first = "repair" if {family(k) for k in now} & MEMORY else "reinit"
    for response in dict.fromkeys((first, "repair")):
        if not stuck(view.try_out(response, 200)):
            return response, notes
    return "restart", notes


def shaken(view, newest: int) -> bool:
    """Something in the record jumped since the newest checkpoint, and the network is worse than there."""
    worse = examine(view.now, view.R, view.exam)["loss"] > examine(view.held[newest], newest, view.exam)["loss"] + 0.01
    return worse and any(jumped(view, newest, column, 8) for column in range(5))


def jumped(view, since: int, column: int, spreads: float) -> bool:
    """Is a value since then far from the hundred before?"""
    before = [z[column] for z in view.record[since - 100 : since]]
    if not all(map(math.isfinite, before)):
        return True
    mean, limit = statistics.mean(before), spreads * statistics.pstdev(before) + 1e-9
    return any(not abs(z[column] - mean) <= limit for z in view.record[since:])


def stuck(losses: list) -> bool:
    """Does it learn so slowly, and from so far behind, that a new beginning is better?"""
    half, end = as_far_as(average(losses[3:5])), as_far_as(average(losses[8:10]))
    return end < 150 and end - half < 50


def average(losses: list) -> float | None:
    return None if None in losses else statistics.mean(losses)


JUMP = 5  # spreads; 4 to 6 were best in practice


def simple(view) -> tuple[str, dict]:
    """A jump of the training loss since the newest checkpoint: go back. Otherwise: repair."""
    jump = jumped(view, max(view.held), 0, JUMP)
    return ("back-new" if jump else "repair"), {"jump": jump}


# Best in practice of all sets of two to five out of nothing, back-new, reinit, reset, repair,
# each tried for 40, 60, 100, 140 or 200 steps.
TRY, TRY_STEPS = ("back-new", "repair"), 100


def try_out(view, which=TRY, steps=TRY_STEPS) -> tuple[str, dict]:
    ends = {}
    for r in which:
        v = average(view.try_out(r, steps)[-2:])
        ends[r] = WORST if v is None else v
    return min(ends, key=ends.get), {"ends": ends}


SYSTEMS = {"doctor": doctor, "simple": simple, "try": try_out}


def main() -> None:
    import anr2

    world = object.__new__(anr2.World)
    world.teach, exam = anr2.teacher(anr2.TEACHER), anr2.examples(98765, 2048)
    seen: list = [[] for _ in STEPS]
    for seed in range(200, 210):
        world.seed = seed
        case, (model, opt) = world._plain(), anr2.new_run(seed)
        for step in range(STEPS[-1] + 1):
            if step in STEPS:
                seen[STEPS.index(step)].append(examine(anr2.state(model, opt), step, exam))
            case.step(model, opt, step, 0, anr2.LR)
    out = {}
    for key in seen[0][0]:
        columns = [[m[key] for m in at] for at in seen]
        out[key] = {
            "mean": [round(statistics.mean(c), 5) for c in columns],
            "spread": round(max(statistics.stdev(c) for c in columns[8:]), 5),  # from step 450 on
        }
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
