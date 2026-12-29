"""ANR-2: judge the runs (ANR2_REGISTRATION.md, sections 4 to 6).

python anr2_judge.py gate OUT     # raw/known and raw/healthy of the practice
python anr2_judge.py test OUT     # raw/new, raw/known and raw/healthy of the hidden run
"""

from __future__ import annotations

import gzip
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "campaign4" / "ws4")]

from analyze import holm, wilcoxon_exact  # noqa: E402  (as in WS4)
from anr1 import END, T  # noqa: E402
from anr2 import RESPONSES, World  # noqa: E402

SYSTEMS = ("doctor", "simple", "try")
mean = statistics.mean


def load(out: Path, what: str) -> tuple[dict, list[str]]:
    """table[kind][form][response or system] = lost steps of all seeds; what W1 and W2 found wrong."""
    table: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    wrong = []
    for file in sorted((out / "raw" / what).glob("*.jsonl.gz")):
        first, *cases = [json.loads(z) for z in gzip.decompress(file.read_bytes()).splitlines()]
        world = object.__new__(World)
        world.clean, world.target = first["undisturbed"], World.average(first["undisturbed"][-5:])
        for c in cases:
            limit = END - world.needed(c["R"])
            to = table[c["kind"]][c["form"]]
            for r, n in c["lost"].items():
                to[r].append(limit if n is None else n)
            for s, x in c["choices"].items():
                to[s].append(limit if x["lost"] is None else x["lost"])
                to[s + " chose"].append(x["response"])
                to[s + " not recovered"].append(x["lost"] is None)
            wrong += [f"{c['seed']} {c['kind']} {c['form']} {w}" for w in check(c, first)]
    return table, wrong


def check(c: dict, first: dict) -> list[str]:
    if c["kind"] == "healthy":
        return [] if all(first["digests"][k] == v for k, v in c["digests"].items()) else ["W2"]
    wrong = []
    steps = sorted(c["digests"], key=int)
    equal = [c["digests"][k] == first["digests"][k] for k in steps]
    if equal[-1] is not (c["form"] == "early") or (c["form"] == "late" and any(equal)):
        wrong.append("W2")
    if c["form"] == "early" and not c["of_the_data"]:
        undisturbed = {x[1]: x[2] for x in first["undisturbed"]}
        same = all(undisturbed[n] == v for _, n, v in c["branches"]["back"]["losses"] if n <= T)
        if not same or c["lost"]["back"] != c["R"] - int(steps[-1]):
            wrong.append("W1")
    return wrong


def by_kind(table: dict) -> tuple[dict, list]:
    """One number for each kind and way: the average over its harmful forms. Harmless forms are named."""
    kinds, harmless = {}, []
    for kind, forms in table.items():
        left = [f for f, t in forms.items() if statistics.median(t["nothing"]) >= 100]
        harmless += [f"{kind} {f}" for f in forms if f not in left]
        if left:
            kinds[kind] = {w: mean(mean(forms[f][w]) for f in left) for w in (*RESPONSES, *SYSTEMS)}
            kinds[kind]["perfect"] = mean(min(mean(forms[f][r]) for r in RESPONSES) for f in left)
    return kinds, harmless


def averages(kinds: dict) -> dict:
    return {w: mean(k[w] for k in kinds.values()) for w in next(iter(kinds.values()))}


def healthy(table: dict) -> dict:
    t = table["healthy"]["early"]
    out = {
        s: {"cases": len(t[s]), "nothing": t[s + " chose"].count("nothing"), "average_lost": mean(t[s])}
        for s in SYSTEMS
    }
    d = out["doctor"]
    share = d["nothing"] / d["cases"]
    return {"systems": out, "holds": d["cases"] == 100 and share >= 0.9 and d["average_lost"] <= 20, "share": share}


def judge(kinds: dict) -> dict:
    average = averages(kinds)
    single = min(RESPONSES, key=average.get)
    d2 = {}
    for opponent, way in (("best_single", single), ("simple", "simple"), ("try", "try")):
        saved = [k[way] - k["doctor"] for k in kinds.values()]
        d2[opponent] = {"average_saved": mean(saved), "saved": dict(zip(kinds, saved, strict=True))}
        d2[opponent]["p"] = wilcoxon_exact(saved)["p"]
    for o, p in holm({o: t["p"] for o, t in d2.items()}).items():
        d2[o] |= {"p_holm": p, "holds": d2[o]["average_saved"] >= 100 and p < 0.05}
    worse = {n: k["doctor"] - min(k[single], k["simple"], k["try"]) for n, k in kinds.items()}
    right = [n for n, w in worse.items() if w <= 50]
    best = min(average[single], average["simple"], average["try"])
    gap = best - average["perfect"]
    return {
        "best_single": single,
        "average_lost": average,
        "D2": {"against": d2, "holds": all(t["holds"] for t in d2.values())},
        "D3": {
            "worse_than_best_opponent": worse,
            "right": len(right),
            "of": len(kinds),
            "holds": len(right) >= 0.75 * len(kinds),
        },
        "share_of_the_gap_closed": (best - average["doctor"]) / gap if gap else None,
    }


def plain(table: dict) -> dict:
    ways = (*RESPONSES, *SYSTEMS)
    return {
        kind: {
            form: {
                "average_lost": {w: mean(t[w]) for w in ways if len(t[w]) == len(t["doctor"])},
                "chose": {s: dict(Counter(t[s + " chose"])) for s in SYSTEMS},
                "not_recovered": {s: sum(t[s + " not recovered"]) for s in SYSTEMS},
            }
            for form, t in forms.items()
        }
        for kind, forms in table.items()
    }


def main() -> None:
    what, out = sys.argv[1], Path(sys.argv[2])
    known, wrong = load(out, "known")
    well, w = load(out, "healthy")
    kinds, harmless = by_kind(known)
    res = {
        "wrong": wrong + w,
        "healthy": healthy(well),
        "known": {"harmless": harmless, "kinds": kinds, **judge(kinds)},
    }
    tables = {"known": plain(known), "healthy": plain(well)}
    res["D1"] = res["healthy"]["holds"]
    if what == "gate":
        a, single = res["known"]["average_lost"], res["known"]["best_single"]
        res["saved_against_best_single"] = a[single] - a["doctor"]
        res["passed"] = res["healthy"]["share"] >= 0.9 and res["saved_against_best_single"] >= 100
    else:
        new, w = load(out, "new")
        kinds, harmless = by_kind(new)
        res["wrong"] += w
        res["new"] = {"harmless": harmless, "kinds": kinds, **judge(kinds)}
        res["D2"], res["D3"] = res["new"]["D2"]["holds"], res["new"]["D3"]["holds"]
        tables["new"] = plain(new)
    (out / f"{what}.json").write_text(json.dumps({**res, "tables": tables}, indent=1) + "\n")
    for part in ("known", "new"):
        for kind, forms in tables.get(part, {}).items():
            for form, t in forms.items():
                a = t["average_lost"]
                print(f"{kind} {form}".ljust(24), *(f"{w}={a[w]:.0f}" for w in a), t["chose"]["doctor"])
        if part in res:
            print(part, json.dumps({k: v for k, v in res[part].items() if k != "kinds"}, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("known", "new")}, indent=1))


if __name__ == "__main__":
    main()
