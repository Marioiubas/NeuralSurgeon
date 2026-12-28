"""CKP-1: test the new faults on practice worlds (section 5, point 4).

    python ckp1_faulttest.py OUT      # writes OUT/kinds.json, the first 12 kinds without a fault of construction

Every kind, with every strength, in six worlds (ReLU, GELU and tanh, Adam and AdamW). It says
nothing about how much harm a kind does or whether a program notices it.
"""

from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ckp1 import Case
from ckp1_faults import Fault
from ckp1_judge import valid
from ckp1_world import ACT, OPT, World, draw

GROUPS, WANTED, FIRST = ("data", "weights", "optimizer", "step"), 12, 3_000_000


def rules(f: Fault) -> list[str]:
    own = [m for m in ("batch", "before", "gradients") if getattr(type(f), m) is not getattr(Fault, m)]
    named = f.group in GROUPS and f.name.isidentifier() and f.name == f.name.lower() and len(f.strengths) == 3
    return [w for w, bad in (("name", not named), ("methods", not own), ("length", not 1 <= f.length <= 50)) if bad]


def finite(case: Case) -> bool:
    weights, memory = case.held[max(case.held)]
    numbers = [*weights.values(), *(t for st in memory["state"].values() for t in st.values())]
    return all(bool(t.isfinite().all()) for t in numbers)


def in_world(seed: int) -> dict:
    from ckp1_new_faults import NEW

    world, wrong = World(seed, 0), {}
    for f in NEW:
        found = set(rules(f))
        for strength in f.strengths if not found else ():
            try:
                case, again = Case(world, f, strength), Case(world, f, strength)
            except Exception as e:  # a program that fails breaks the rules
                found.add(f"{type(e).__name__}: {e}")
                break
            digests = {str(c): d for c, d in world.digests.items()}
            line = {"case": f.name, "newest_clean": case.clean, "undisturbed_digests": digests}
            line["digests"] = {str(c): d for c, d in case.digests.items()}
            found |= {"V1"} if valid(line) else set()
            found |= set() if case.digests == again.digests else {"not repeatable"}
            found |= set() if finite(case) else {"not finite"}
            found |= set() if all(math.isfinite(v) for z in case.record for v in z) else {"record not finite"}
        wrong[f.name] = sorted(found)
    return wrong


def main() -> None:
    from ckp1_new_faults import NEW

    out, seeds, seed = Path(sys.argv[1]), {}, FIRST
    while len(seeds) < len(ACT) * len(OPT):  # one world for each activation and optimizer
        cfg = draw(seed, 0)
        seeds.setdefault((cfg["act"], cfg["opt"]), seed)
        seed += 1
    assert len({f.name for f in NEW}) == len(NEW)
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(in_world, seeds.values()))
    wrong = {f.name: sorted({w for r in results for w in r[f.name]}) for f in NEW}
    # A record that is not finite is allowed (a real run can do that); it is only listed.
    good = [n for n, w in wrong.items() if not set(w) - {"record not finite"}]
    out.mkdir(parents=True, exist_ok=True)
    found = {"worlds": list(seeds.values()), "wrong": wrong, "used": good[:WANTED]}
    (out / "kinds.json").write_text(json.dumps(found, indent=1) + "\n")
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
