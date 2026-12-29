"""CKP-2: test the new faults on practice worlds (section 4).

    python ckp2_faulttest.py OUT      # writes OUT/kinds.json, the first 12 kinds without a fault of construction

Every kind, with every strength, in nine worlds (each family with ReLU, GELU and tanh; both
optimizers, with and without clipping). It says nothing about how much harm a kind does or whether a program notices it.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ckp2 import Case
from ckp2_faults import Fault
from ckp2_judge import valid
from ckp2_world import ACT, FAMILIES, World, draw

import neuralsurgeon as ns

GROUPS, WANTED, FIRST = ("data", "weights", "optimizer", "step"), 12, 3_000_000


def rules(f: Fault) -> list[str]:
    own = [m for m in ("batch", "before", "gradients") if getattr(type(f), m) is not getattr(Fault, m)]
    named = f.group in GROUPS and f.name.isidentifier() and f.name == f.name.lower() and len(f.strengths) == 3
    return [w for w, bad in (("name", not named), ("methods", not own), ("length", not 1 <= f.length <= 50)) if bad]


def finite(case: Case) -> bool:
    weights, memory = case.held[max(case.held)]
    numbers = [*weights.values(), *(t for st in memory["state"].values() for t in st.values())]
    return all(bool(t.isfinite().all()) for t in numbers)


def recorded(world: World, f: Fault, strength) -> tuple[dict, bool, bool]:
    """Digests of the run, and whether the last snapshot and the recorded losses are finite."""
    with tempfile.TemporaryDirectory() as folder:
        case = Case(world, Path(folder), f, strength)
        losses = ns.open(case.path).scalar("loss")[1].tolist()
        line = {"case": f.name, "newest_clean": case.clean, "digests": {str(c): d for c, d in case.digests.items()}}
        return line, finite(case), all(map(math.isfinite, losses))


def in_world(job: tuple) -> dict:
    from ckp2_new_faults import NEW

    world, wrong = World(*job, 0), {}
    for f in NEW:
        found = set(rules(f))
        for strength in f.strengths if not found else ():
            try:
                (line, good, losses), (again, *_) = recorded(world, f, strength), recorded(world, f, strength)
            except Exception as e:  # a program that fails breaks the rules
                found.add(f"{type(e).__name__}: {e}")
                break
            line["undisturbed_digests"] = {str(c): d for c, d in world.digests.items()}
            found |= {"V1"} if valid(line) else set()
            found |= set() if line["digests"] == again["digests"] else {"not repeatable"}
            found |= set() if good else {"not finite"}
            found |= set() if losses else {"record not finite"}
        wrong[f.name] = sorted(found)
    return wrong


def main() -> None:
    from ckp2_new_faults import NEW

    out, seeds, seed = Path(sys.argv[1]), {}, FIRST
    for i, family in enumerate(FAMILIES):  # three worlds each: every activation, optimizer and clipping vary
        for j, act in enumerate(ACT):
            while True:
                cfg, seed = draw(family, seed, 0), seed + 1
                if (cfg["act"], cfg["opt"] == "adam", bool(cfg["clip"])) == (act, (i + j) % 2 == 0, j != i):
                    break
            seeds[family, act] = (family, seed - 1)
    assert len({f.name for f in NEW}) == len(NEW)
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(in_world, seeds.values()))
    wrong = {f.name: sorted({w for r in results for w in r[f.name]}) for f in NEW}
    # A recorded loss that is not finite is allowed (a real run can do that); it is only listed.
    good = [n for n, w in wrong.items() if not set(w) - {"record not finite"}]
    out.mkdir(parents=True, exist_ok=True)
    found = {"worlds": list(seeds.values()), "wrong": wrong, "used": good[:WANTED]}
    (out / "kinds.json").write_text(json.dumps(found, indent=1) + "\n")
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
