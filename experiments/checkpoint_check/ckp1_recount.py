"""CKP-1, the second count (V4): the same questions, counted again from the raw files alone.

Written from CKP1_REGISTRATION.md and benchmarks/checkpoint_check/ckp1/README.md, without knowledge of the first count.
Averages are exact fractions, so equal numbers are equal (ties and zeros in the signed-rank test).

    python ckp1_recount.py OUT [RESULT.json]

reads OUT/raw/*.json.gz, writes OUT/recount.json; exit code 1 if a check is broken or a number differs.
"""

import gzip
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

HELD = range(600, 1501, 100)
NEWEST, LIMIT, STEP = 1500, 5000, 20
RIVALS = ("newest", "jump", "best-loss")
PROGRAMS = ("check", *RIVALS)
TOLERANCE = 1e-6


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def recovered_at(run, target):
    """Executed steps at the first measurement whose last five are all finite and on average at most the target."""
    for i in range(4, len(run)):
        last = [loss for _, _, loss in run[i - 4 : i + 1]]
        if all(map(finite, last)) and math.fsum(last) / 5 <= target:
            return run[i][0]
    return None


def count_case(d):
    """Everything that follows from the losses of one case."""
    end = [loss for _, _, loss in d["undisturbed"][-5:]]
    if len(end) < 5 or not all(map(finite, end)):
        raise ValueError("the undisturbed run has no finite end")
    target = math.fsum(end) / 5
    needed = recovered_at([m for m in d["undisturbed"] if m[0] > NEWEST], target)
    if needed is None:
        raise ValueError("the undisturbed run does not reach its own target")
    clean, limit = d["newest_clean"], LIMIT - needed
    lost = {}
    for c, run in d["branches"].items():
        at = recovered_at(run, target)
        lost[int(c)] = None if at is None else at - needed

    def uncut(c):
        base = lost[max(c, clean)]
        return None if base is None else base + max(0, clean - c)

    cost = {c: limit if uncut(c) is None else min(uncut(c), limit) for c in HELD}
    chosen = {p: v["checkpoint"] for p, v in d["choices"].items()}
    return {
        "kind": d["kind"],
        "clean": clean,
        "target": target,
        "needed": needed,
        "lost": lost,
        "cost": cost,
        "chosen": chosen,
        "chosen_lost": {p: uncut(c) for p, c in chosen.items()},
        "program_cost": {**{p: cost[c] for p, c in chosen.items()}, "perfect": min(cost.values())},
    }


def broken_in(d, name):
    """Broken checks of one file, including V1."""
    bad = []
    clean, begin, kind = d["newest_clean"], d["begin"], d["kind"]
    number = d["case"].removeprefix(f"{kind}-")
    if name != f"{d['case']}.json.gz" or not number.isdigit():
        bad.append("file name, case and kind do not fit together")
    if kind == "healthy":
        if begin is not None or clean != NEWEST:
            bad.append(f"healthy, but begin {begin} and newest_clean {clean}")
    elif not (isinstance(begin, int) and 701 <= begin <= 1450 and clean == begin // 100 * 100):
        bad.append(f"begin {begin} and newest_clean {clean} do not fit")
    if [m[:2] for m in d["undisturbed"]] != [[s, s] for s in range(STEP, 2501, STEP)]:
        bad.append("undisturbed: not measured every 20 steps up to 2500")
    if sorted(map(int, d["branches"])) != list(range(clean, NEWEST + 1, 100)):
        bad.append(f"branches exist for {sorted(map(int, d['branches']))}")
    for c, run in d["branches"].items():
        executed, model = [m[0] for m in run], [m[1] for m in run]
        if not run or executed[0] <= NEWEST or executed[-1] > LIMIT:
            bad.append(f"branch {c}: empty, or executed steps outside {NEWEST + 1}..{LIMIT}")
        if any(b <= a for a, b in pairwise(executed)):
            bad.append(f"branch {c}: executed steps do not grow")
        if model and model[0] <= int(c):
            bad.append(f"branch {c}: model steps start at {model[0]}")
        if any(b - a != STEP for a, b in pairwise(model)):
            bad.append(f"branch {c}: model steps do not grow by {STEP}")
    if set(map(int, d["lost"])) != set(map(int, d["branches"])):
        bad.append("lost and branches are not about the same checkpoints")
    bad += [f"no choice of {p}" for p in PROGRAMS if p not in d["choices"]]
    bad += [f"{p} chose {v['checkpoint']}" for p, v in d["choices"].items() if v["checkpoint"] not in HELD]
    if d["choices"].get("newest", {}).get("checkpoint") != NEWEST:
        bad.append("newest did not choose the newest")
    ours, theirs = d["digests"], d["undisturbed_digests"]
    if not set(ours) == set(theirs) == set(map(str, HELD)):
        bad.append("V1: digests are missing")
    else:
        bad += [f"V1: checkpoint {c}" for c in HELD if (ours[str(c)] == theirs[str(c)]) != (c <= clean)]
    return bad


def loose_ends(d, case):
    """A run ends when it has recovered or at the limit. Anything else is shown, but breaks nothing."""
    out = []
    for c, run in d["branches"].items():
        lost = case["lost"][int(c)]
        end = LIMIT if lost is None else lost + case["needed"]
        if run[-1][0] != end:
            out.append(f"branch {c} ends at {run[-1][0]}, by the rules at {end}")
    return out


def wilcoxon(differences):
    """Exact two-sided signed-rank test: zeros dropped, average ranks, all signs equally likely."""
    d = sorted((x for x in differences if x != 0), key=abs)
    if not d:
        return 1.0
    sizes = [abs(x) for x in d]
    # Twice the average rank of a group of equals is a whole number: first rank + last rank.
    ranks = [2 * sizes.index(s) + 1 + sizes.count(s) for s in sizes]
    ways = Counter({0: 1})
    for r in ranks:
        more = Counter(ways)
        for total, n in ways.items():
            more[total + r] += n
        ways = more
    plus = sum(r for r, x in zip(ranks, d) if x > 0)
    small = min(plus, sum(ranks) - plus)
    return min(1.0, float(Fraction(2 * sum(n for t, n in ways.items() if t <= small), 2 ** len(d))))


def holm(p):
    out, worst = {}, 0.0
    for i, name in enumerate(sorted(p, key=p.get)):
        worst = max(worst, min(1.0, (len(p) - i) * p[name]))
        out[name] = worst
    return out


def mean(values):
    values = list(values)
    return Fraction(sum(values)) / len(values)


def averages(cases):
    names = [p for p in cases[0]["program_cost"] if all(p in c["program_cost"] for c in cases)]
    return {p: mean(c["program_cost"][p] for c in cases) for p in names}


def judge(cases):
    groups = defaultdict(list)
    for c in cases:
        groups[c["kind"]].append(c)
    healthy = groups.pop("healthy", [])
    kinds = {k: averages(v) for k, v in sorted(groups.items())}
    named = {p: sum(c["chosen"].get(p) == NEWEST for c in healthy) for p in PROGRAMS}
    k1 = len(healthy) == 100 and named["check"] >= 95

    used = [k for k in kinds if kinds[k]["newest"] >= 50]
    k2 = {"harmless_kinds": [k for k in kinds if k not in used], "average_lost": {}, "best_rival": None, "room": None}
    k2 |= {"share_closed": None, "against": {}, "answer": "nothing to win"}
    if used:
        names = [p for p in kinds[used[0]] if all(p in kinds[k] for k in used)]
        lost = {p: mean(kinds[k][p] for k in used) for p in names}
        best = min(RIVALS, key=lost.get)
        room = lost[best] - lost["perfect"]
        share = (lost[best] - lost["check"]) / room if room else None
        saved = {r: [kinds[k][r] - kinds[k]["check"] for k in used] for r in RIVALS}
        p = {r: wilcoxon(saved[r]) for r in RIVALS}
        p_holm = holm(p)
        against = {}
        for r in RIVALS:
            better = mean(saved[r]) > 0 and p_holm[r] < 0.05
            against[r] = {"average_saved": mean(saved[r]), "p": p[r], "p_holm": p_holm[r], "holds": better}
        won = all(a["holds"] for a in against.values()) and share is not None and share >= Fraction(1, 2)
        k2 |= {"average_lost": lost, "best_rival": best, "room": room, "share_closed": share, "against": against}
        k2["answer"] = "nothing to win" if room < 100 else "holds" if won else "fails"

    def unsafe(c):
        return c["chosen"]["check"] > c["clean"] and c["program_cost"]["check"] - c["cost"][c["clean"]] >= 100

    by_kind = {k: mean(map(unsafe, groups[k])) for k in kinds}
    faulty = [c for v in groups.values() for c in v]
    share = mean(map(unsafe, faulty)) if faulty else None
    safe = share is not None and share <= Fraction(1, 10) and max(by_kind.values()) <= Fraction(1, 2)
    result = {
        "K1": k1,
        "healthy": {"cases": len(healthy), "newest_named": named},
        "K2": k2,
        "K3": {"unsafe_share": share, "by_kind": by_kind, "holds": safe},
        "kinds": kinds,
    }
    v5 = statistics.median(abs(c["cost"][NEWEST]) for c in healthy) if healthy else None
    return result, v5, {"healthy": averages(healthy)} if healthy else {}


def plain(x):
    """Fractions as numbers, keys as text: ready for strict JSON."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return float(x) if isinstance(x, Fraction) else x


def compare(mine, theirs, where=""):
    """Everything counted here must be there and equal; what only the other file has is not looked at."""
    if isinstance(mine, dict) and isinstance(theirs, dict):
        out = [
            f"{where}{k}: only in the result" for k in theirs if k not in mine and where in ("kinds.", "K3.by_kind.")
        ]
        for k, v in mine.items():
            if k in theirs:
                out += compare(v, theirs[k], f"{where}{k}.")
            elif k != "jump-4":  # only reported, not asked for
                out.append(f"{where}{k}: not in the result")
        return out
    if where == "K2.harmless_kinds." and isinstance(theirs, list):
        mine, theirs = sorted(mine), sorted(theirs)
    numbers = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (mine, theirs))
    same = abs(mine - theirs) <= TOLERANCE if numbers else type(mine) is type(theirs) and mine == theirs
    return [] if same else [f"{where[:-1]}: counted {mine}, result {theirs}"]


def main(argv):
    if len(argv) not in (2, 3):
        sys.exit(__doc__)
    out = Path(argv[1])
    files = sorted((out / "raw").glob("*.json.gz"))
    if not files:
        sys.exit(f"no raw files in {out / 'raw'}")
    cases, broken, look, stored = {}, [], [], []
    seen, strengths = Counter(), defaultdict(set)
    compared = 0
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as handle:
            d = json.load(handle)
        name = d["case"]
        seen[name] += 1
        seen[f"seed {d['seed']}"] += 1
        broken += [f"{name}: {b}" for b in broken_in(d, f.name)]
        try:
            case = count_case(d)
            look += [f"{name}: {x}" for x in loose_ends(d, case)]
        except (ValueError, KeyError, IndexError) as e:
            broken.append(f"{name}: cannot be counted, left out ({type(e).__name__}: {e})")
            continue
        number = name.rpartition("-")[2]
        if number.isdigit():
            case["level"] = int(number) % 3
            strengths[d["kind"], case["level"]].add(json.dumps(d["strength"], sort_keys=True))
        cases[name] = case
        pairs = [(f"lost from {c}", v, d["lost"].get(str(c), "missing")) for c, v in case["lost"].items()]
        pairs += [(f"choice of {p}", v, d["choices"][p]["lost"]) for p, v in case["chosen_lost"].items()]
        compared += len(pairs)
        stored += [f"{name}: {what}: counted {a}, stored {b}" for what, a, b in pairs if a != b]
    broken += [f"{name}: {n} times" for name, n in seen.items() if n > 1]
    # The number of a case gives its strength; what the file stores is the setting of the fault for that strength.
    for kind in sorted({k for k, _ in strengths} - {"healthy"}):
        values = [strengths[kind, level] for level in range(3) if (kind, level) in strengths]
        if any(len(v) != 1 for v in values) or len(set().union(*values)) != len(values):
            broken.append(f"{kind}: stored strengths do not follow the number of the case")
    if not cases:
        sys.exit("\n".join(["no case can be counted", *broken]))

    exact, v5, healthy = judge(list(cases.values()))
    result = plain(exact)
    if v5 is not None and v5 > 60:
        broken.append(f"V5: median {v5} is above 60")
    differences = []
    if len(argv) == 3:
        theirs = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
        mine = {**result, "kinds": dict(result["kinds"])}
        if "healthy" in theirs.get("kinds", {}):
            mine["kinds"] |= plain(healthy)
        differences = compare(mine, theirs)

    report = {
        **result,
        "healthy_average_cost": plain(healthy.get("healthy")),
        "V1": not any(": V1: " in b for b in broken),
        "V5": v5,
        "stored_compared": compared,
        "stored_differences": stored,
        "broken_checks": broken,
        "to_look_at": look,
        "result_differences": differences if len(argv) == 3 else None,
        "cases": plain(cases),
    }
    text = json.dumps(report, indent=1, allow_nan=False)
    (out / "recount.json").write_text(text + "\n", encoding="utf-8")

    k2, k3, healthy_cases = result["K2"], result["K3"], result["healthy"]["cases"]
    print(f"{len(cases)} of {len(files)} files counted, {healthy_cases} healthy, {len(result['kinds'])} kinds of fault")
    print(f"Stored numbers: {compared} compared, {len(stored)} different")
    print(f"V1 {'holds' if report['V1'] else 'BROKEN'}; V5 median {v5}")
    print(f"K1 {'holds' if result['K1'] else 'fails'}: newest named {result['healthy']['newest_named']}")
    print(f"K2 {k2['answer']}: best rival {k2['best_rival']}, room {k2['room']}, share closed {k2['share_closed']}")
    print(f"   average lost {k2['average_lost']}; harmless {k2['harmless_kinds']}")
    for r, a in k2["against"].items():
        print(f"   against {r}: {a}")
    print(f"K3 {'holds' if k3['holds'] else 'fails'}: unsafe share {k3['unsafe_share']}")
    for k, v in result["kinds"].items():
        numbers = "  ".join(f"{p} {x:.1f}" for p, x in v.items())
        size = sum(c["kind"] == k for c in cases.values())
        print(f"   {k} ({size} cases): {numbers}  unsafe {k3['by_kind'][k]:.2f}")
    sections = [("BROKEN", broken), ("STORED DIFFERS", stored), ("RESULT DIFFERS", differences), ("look at", look)]
    for title, lines in sections:
        for line in lines:
            print(f"{title}: {line}")
    if len(argv) == 3 and not differences:
        print("The result is the same.")
    return 1 if broken or stored or differences else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
