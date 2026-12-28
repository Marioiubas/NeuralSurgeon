"""ANR-2: check the new faults and find their strengths (section 4, points 4 and 5; W1, W2).

    python anr2_strengths.py OUT     # practice seeds 200-204; writes OUT/strengths.json

A kind is dropped if it breaks a rule of its construction or never costs `nothing` 400 steps.
"""

from __future__ import annotations

import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from anr1 import END, PRACTICE, T
from anr2 import FORMS, Case, World
from anr2_faults import Fault

GROUPS = ("data", "weights", "optimizer", "step")
WANTED, HARM = 12, 400


def rules(f: Fault) -> list[str]:
    own = {m for m in ("batch", "before", "gradients") if getattr(type(f), m) is not getattr(Fault, m)}
    wrong = []
    if f.group not in GROUPS or not f.name.isidentifier() or len(f.strengths) != 3:
        wrong.append("name, group or strengths")
    if not own or (f.of_the_data and own != {"batch"}):
        wrong.append("methods")
    if not 1 <= f.length <= (50 if f.of_the_data else 15):
        wrong.append("length")
    return wrong


def checks(case: Case) -> list[str]:
    """W1 and W2 on one case."""
    world, wrong = case.world, []
    equal = [case.digests[c] == world.digests[c] for c in sorted(case.held)]
    if equal[-1] is not (case.form == "early") or (case.form == "late" and any(equal)):
        wrong.append("W2")
    if case.form == "early" and not case.fault.of_the_data:
        undisturbed = {x[1]: x[2] for x in world.clean}
        same = all(undisturbed[n] == v for _, n, v in case.branch("back")["losses"] if n <= T)
        if not same or case.lost("back") != case.R - max(case.held):
            wrong.append("W1")
    return wrong


def one(number: int, strength: int, seed: int) -> dict:
    from anr2_new_faults import NEW

    f, world, out = NEW[number], World(seed), {"wrong": [], "lost": {}}
    for form in FORMS:
        case = Case(seed, f, f.strengths[strength], form, world)
        again = Case(seed, f, f.strengths[strength], form, world)
        out["wrong"] += checks(case) + ([] if case.digests == again.digests else ["not repeatable"])
        n = case.lost("nothing")
        out["lost"][form] = END - world.needed(case.R) if n is None else n
    return out


def main() -> None:
    from anr2_new_faults import NEW

    out, found, log = Path(sys.argv[1]), {}, []
    assert len({f.name for f in NEW}) == len(NEW)
    with ProcessPoolExecutor(4) as pool:
        for i, f in enumerate(NEW):
            entry: dict = {"kind": f.name, "group": f.group, "wrong": rules(f), "tried": []}
            log.append(entry)
            for k in range(3) if not entry["wrong"] else ():
                try:
                    runs = [x.result() for x in [pool.submit(one, i, k, s) for s in PRACTICE]]
                except Exception as e:  # a program that fails breaks the rules
                    entry["wrong"].append(f"{type(e).__name__}: {e}")
                    break
                entry["wrong"] = sorted({w for r in runs for w in r["wrong"]})
                median = {form: statistics.median(r["lost"][form] for r in runs) for form in FORMS}
                entry["tried"].append({"strength": f.strengths[k], "median_lost": median})
                if entry["wrong"]:
                    break
                if max(median.values()) >= HARM:
                    if len(found) < WANTED:
                        found[f.name] = f.strengths[k]
                    break
            print(entry, flush=True)
    (out / "strengths.json").write_text(json.dumps(found, indent=1) + "\n")
    (out / "strengths_log.json").write_text(json.dumps(log, indent=1) + "\n")
    print(len(found), "kinds used:", *found)


if __name__ == "__main__":
    main()
