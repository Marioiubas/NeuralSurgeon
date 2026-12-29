"""ANR-1: judge the runs (ANR1_REGISTRATION.md, sections 6 and 7).

    python anr1_judge.py names OUT SEED ...   # part 1: writes OUT/names.json
    python anr1_judge.py test OUT SEED ...    # part 2: tests these names, writes OUT/result.json

Part 1 only names, part 2 only tests. Both check V1, V3 and V4 on their seeds.
"""

from __future__ import annotations

import gzip
import json
import statistics
import sys
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "campaign4" / "ws4")]

from analyze import holm, wilcoxon_exact  # noqa: E402  (as in WS4)
from anr1 import END, GOING_BACK, IN_PLACE, SITUATIONS, T, lost  # noqa: E402

BACK = (*GOING_BACK, "restart")
RESPONSES = ("nothing", *BACK, *IN_PLACE[1:])
ENOUGH = 100


def load(out: Path, seeds: list[int]) -> tuple[dict, dict, list[str]]:
    """counted[situation][response][seed], lost steps or null, and what the checks found wrong."""
    counted: dict = {k: {r: {} for r in RESPONSES} for k in SITUATIONS}
    lost_, wrong = {k: {r: {} for r in RESPONSES} for k in SITUATIONS}, []
    for seed in seeds:
        runs = [json.loads(z) for z in gzip.decompress((out / "raw" / f"{seed}.jsonl.gz").read_bytes()).splitlines()]
        clean = runs[0]
        own = lost({"losses": clean["losses"]}, clean)
        assert own == 0 and len(runs) == 41
        needed = next(n for n in range(T - 1000, T + 1) if lost({"losses": clean["losses"][: n // 20]}, clean) == 0)
        for run in runs[1:]:
            n = lost(run, clean)
            for k in run["situations"]:
                lost_[k][run["response"]][seed] = n
                counted[k][run["response"]][seed] = END - needed if n is None else n
                wrong += [f"{seed} {k} {run['response']}: {w}" for w in check(k, run, clean, n)]
    return counted, lost_, wrong


def check(k: str, run: dict, clean: dict, n: int | None) -> list[str]:
    r, bad = run["response"], []
    if k == "S1" and r == "back":
        undisturbed = {x[1]: x[2] for x in clean["losses"]}
        after = [x for x in run["losses"] if x[0] > 985 and x[1] <= T]
        same = all(undisturbed[x[1]] == x[2] for x in after) and run["digests"][str(T)] == clean["digests"][str(T)]
        if not (same and n == 5 and len(after) == 51):
            bad.append("V1")
    if r == "nothing" or r in GOING_BACK:
        for c in SITUATIONS[k][1]:
            if (run["digests"][str(c)] != clean["digests"][str(c)]) != (k in ("S4", "S5")):
                bad.append(f"V3 at {c}")
    if k == "S3" and r in ("back", "back-new") and run["bad_batches"] != [5, 20 if r == "back" else 0]:
        bad.append("V4")
    return bad


def mean(x: dict) -> float:
    return statistics.mean(x.values())


def names(counted: dict) -> dict:
    harmless = [k for k in SITUATIONS if statistics.median(counted[k]["nothing"].values()) < ENOUGH]
    left = [k for k in SITUATIONS if k not in harmless]
    m = {k: {r: mean(counted[k][r]) for r in RESPONSES} for k in left}

    def least(k, of):
        return min(of, key=lambda r: m[k][r])

    best = {k: least(k, RESPONSES) for k in left}
    pairs = {
        (a, b): min(m[a][best[b]] - m[a][best[a]], m[b][best[a]] - m[b][best[b]])
        for a, b in combinations(left, 2)
        if best[a] != best[b]
    }
    return {
        "harmless": harmless,
        "best": best,
        "best_going_back": {k: least(k, BACK) for k in left},
        "best_not_going_back": {k: least(k, [r for r in RESPONSES if r not in BACK]) for k in left},
        "single": min(RESPONSES, key=lambda r: statistics.mean(m[k][r] for k in left)) if left else None,
        "pair": list(max(pairs, key=pairs.get)) if pairs else None,
        "average_lost": m,
    }


def compare(worse: dict, better: dict) -> dict:
    d = [worse[s] - better[s] for s in sorted(worse)]
    p = wilcoxon_exact(d)["p"] if any(d) else 1.0
    return {"saved": d, "median_saved": statistics.median(d), "p": p}


def judge(counted: dict, n: dict) -> dict:
    left = list(n["best"])
    r1 = {
        k: {
            "in_place": n["best_not_going_back"][k],
            "going_back": n["best_going_back"][k],
            **compare(counted[k][n["best_going_back"][k]], counted[k][n["best_not_going_back"][k]]),
        }
        for k in left
        if k != "S1"
    }
    seeds = list(counted["S1"]["nothing"])

    def averaged(response):
        return {s: statistics.mean(counted[k][response(k)][s] for k in left) for s in seeds}

    r2 = {"status": "not measured"}
    if len(left) >= 4:
        r2 = {"single": n["single"], **compare(averaged(lambda k: n["single"]), averaged(lambda k: n["best"][k]))}
    r3 = {}
    if n["pair"]:
        for a, b in (n["pair"], n["pair"][::-1]):
            mine, other = n["best"][a], n["best"][b]
            r3[a] = {"best": mine, "other": other, **compare(counted[a][other], counted[a][mine])}
    for tests in (r1, r3):
        for k, p in holm({k: t["p"] for k, t in tests.items()}).items() if tests else ():
            tests[k]["p_holm"] = p
    for t in (*r1.values(), *r3.values(), r2):
        if "p" in t:
            t["holds"] = t["median_saved"] >= ENOUGH and t.get("p_holm", t["p"]) < 0.05
    return {
        "R1": r1,
        "R2": {**r2, "holds": r2.get("holds")},
        "R3": {"tests": r3, "holds": bool(r3) and all(t["holds"] for t in r3.values())},
    }


def main() -> None:
    what, out, seeds = sys.argv[1], Path(sys.argv[2]), [int(s) for s in sys.argv[3:]]
    counted, lost_, wrong = load(out, seeds)
    res = {"seeds": seeds, "wrong": wrong, "lost": lost_, "average_lost": {}, "not_recovered": {}}
    for k in SITUATIONS:
        res["average_lost"][k] = {r: mean(counted[k][r]) for r in RESPONSES}
        res["not_recovered"][k] = {r: sum(v is None for v in lost_[k][r].values()) for r in RESPONSES}
    if what == "names":
        res.update(names(counted))
    else:
        first = json.loads((out / "names.json").read_text())
        assert not set(first["seeds"]) & set(seeds)
        res.update(judge(counted, first))
    (out / {"names": "names.json", "test": "result.json"}[what]).write_text(json.dumps(res, indent=1) + "\n")
    print("wrong:", wrong)
    for k in SITUATIONS:
        print(k, {r: (round(v), res["not_recovered"][k][r]) for r, v in res["average_lost"][k].items()})
    skip = ("seeds", "wrong", "lost", "average_lost", "not_recovered")
    print(json.dumps({k: v for k, v in res.items() if k not in skip}, indent=1))


if __name__ == "__main__":
    main()
