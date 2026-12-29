"""WSP-3: the check of the tasks, which tasks each arm gets, and the score.

    python .../wsp3_score.py plan  tasks.json truth.json scan.json plan.json      before the run; prints counts only
    python .../wsp3_score.py score tasks.json truth.json scan.json plan.json ANSWERS score.json
    python .../wsp3_score.py scan  ANSWERS                                        before the answers are committed

The score refuses a study with a missing answer."""

from __future__ import annotations

import functools
import itertools
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "wsp2")]
from wsp2_score import HARNESS, inputs_in, paired, relevant, same_pair, wilson  # noqa: E402
from wsp3_dev import CELLS, CLEAR, RARE, odd_as_said, wrong  # noqa: E402
from wsp3_net import (  # noqa: E402
    LAYER,
    SHAPES,
    SURFACE,
    Refused,
    arrays,
    change,
    goal,
    listed,
    lot,
    means,
    patch_in,
    says,
    undone,
    values,
)
from wsp3_run import ARMS, LIMIT, MODEL  # noqa: E402
from wsp3_scan import Whole, pick, scan  # noqa: E402

Row = dict[str, Any]
RANDOM = 1000
GROUPS = "RHI"
TRUE = {"R": "change", "H": "fine", "I": "impossible"}
LABEL = {"read": "direct_no_feedback", "part": "direct_no_feedback", "tested": "direct_bounded_feedback"}
KINDS = ("sign", "size", "shift", "zero", "swap")


def size(patch: Row) -> int:
    return sum(map(len, patch.values()))


def cell(task: Row) -> tuple[int, int]:
    return task["layer"], task["max_changed"]


def kinds(task: Row, undo: Row) -> set[str]:
    """What was done to the healthy numbers."""
    net, healthy = task["network"], {}
    for name, entries in undo.items():
        for *p, v in entries:
            healthy[(name, *p)] = (v, net[name][p[0]] if len(p) == 1 else net[name][p[0]][p[1]])
    if len(healthy) == 2:
        (a, now_a), (b, now_b) = healthy.values()
        if (a, b) == (now_b, now_a):
            return {"swap"}
    out = set()
    for place, (old, now) in healthy.items():
        weight = place[0][0] == "W"
        out.add(
            "zero"
            if now == 0
            else "sign"
            if (old * now < 0 and weight) or now == -old
            else "size"
            if weight
            else "shift"
        )
    return out


# ---------------------------------------------------------------- the tasks


@functools.cache
def _scan(task: str) -> Row:
    q = json.loads(task)
    return scan(q, q["layer"])


def check(tasks: list[Row], truth: list[Row], found: Row, practice: bool = False) -> Counter[str]:
    """Rules of FORMAT.md that are broken, with the number of times. Names no task."""
    bad: Counter[str] = Counter()
    task, by = {t["id"]: t for t in tasks}, {t["id"]: t for t in truth}
    ids = {f"t{i + 1:03d}" for i in range(72)}
    if len(tasks) != 72 or len(truth) != 72 or set(task) != ids or set(by) != ids or set(found) != ids:
        return Counter({"not the 72 tasks with truth and scan": 1})
    slots = Counter((by[i]["group"], *cell(task[i])) for i in ids)
    if slots != {(g, *c): 8 for g in GROUPS for c in CELLS}:
        return Counter({"cells": 1})
    ways = {g: Counter(t["way"] for t in truth if t["group"] == g) for g in GROUPS}
    bad["ways"] += ways["R"] != ways["H"] or ways["R"] != ways["I"] or len(ways["R"]) < 3 or min(ways["R"].values()) < 6
    odd, rare, other = Counter[Any](), Counter[Any](), 0
    odds = {g: Counter(t["odd"] for t in truth if t["group"] == g and t["odd"]) for g in GROUPS}
    made_of: Counter[str] = Counter()
    pairs = []
    for i in sorted(ids):
        q, t, r = task[i], by[i], found[i]
        g, (layer, most) = t["group"], cell(q)
        bad["keys"] += set(q) != {"id", "network", "should", "layer", "max_changed"} or set(q["network"]) != set(SHAPES)
        bad["keys"] += set(t) != {"id", "group", "way", "odd", "undo", "why"} | (
            {"same"} if (g, most) == ("I", 3) else set()
        )
        net, want = arrays(q["network"]), goal(q)
        exact = Whole(q)  # refuses more than three digits, and numbers above 50
        well, y = undone(q, t["undo"]), values(net)
        bad["healthy form"] += not means(values(well), want, 0.05).all()
        bad["digits or size of a healthy number"] += any(
            (np.abs(v - np.round(v, 3)) > 1e-12).any() or np.abs(v).max() > 50 for v in well.values()
        )
        bad["undo"] += any(not e for e in t["undo"].values()) or any(
            v == net[k][tuple(p)] for k, e in t["undo"].items() for *p, v in e
        )
        inside, n = set(t["undo"]) <= set(LAYER[layer]), size(t["undo"])
        # R and I: how much is wrong, where, and what the complete scan says
        if g == "H":
            bad["healthy, but undone"] += n != 0
            bad["not healthy"] += not exact.good.all() or not means(y, want, 0.05).all()
        else:
            k = wrong(q)
            bad["number of wrong inputs"] += not 4 <= k <= 128
            rare[g, layer, most] += k <= RARE
            made_of.update(kinds(q, t["undo"]))
        one = _scan(json.dumps(q)) if (g, most) != ("I", 3) and g != "H" else {}
        if (g, most) == ("R", 1):
            bad["place of the fault"] += not inside or n != 1
            bad["no repair by one number"] += not one
            bad["only a point is left"] += bool(one) and not any(pick(s)[1] for s in one.values())
        elif g == "R":
            bad["place of the fault"] += not inside or n not in (2, 3)
            bad["one number is enough"] += bool(one)
        elif g == "I" and most == 1:
            bad["place of the fault"] += (n != 2) if inside else (n != 1 or not set(t["undo"]) <= set(LAYER[3 - layer]))
            other += not inside
            bad["not impossible"] += bool(one)
        elif g == "I":
            p, s = t["same"]
            bad["place of the fault"] += not set(t["undo"]) <= set(LAYER[1]) or n not in (1, 2)
            bad["not impossible"] += bool((exact.h1[p] != exact.h1[s]).any() or (want[p] == want[s]).all())
        bad["the scan says something else"] += r["proven"] and r["says"] != TRUE[g]
        bad["not proven"] += not r["proven"] and (g, most) != ("R", 3)
        if t["odd"]:
            odd[g, layer, most] += 1
            bad["odd, but not as said"] += t["odd"] not in ("dead", "cancel", "large") or not odd_as_said(net, t["odd"])
        bad["number of inputs"] += any(not 2 <= len(relevant(want[:, k] > 0.5)) <= 6 for k in (0, 1))
        bad["share of ones"] += any(not 16 <= want[:, k].sum() <= 240 for k in (0, 1))
        bad["formula too long"] += any(inputs_in(f) > 10 for f in q["should"])
        zeros = {k: (net[k] == 0).mean() for k in ("W1", "W2", "W3")}
        bad["zeros"] += bool(zeros["W1"] > 0.7 or zeros["W2"] > 0.6 or zeros["W3"] > 0.5)
        bad["units for both outputs"] += bool((net["W3"] != 0).all(0).sum() < 2)
        pairs.append((want[:, 0] > 0.5, want[:, 1] > 0.5))
    bad["few or many wrong inputs"] += any(rare[(g, *c)] != 4 for g in "RI" for c in CELLS)
    bad["fault in the other layer"] += other != 8
    bad["number of odd ones"] += any(odd[(g, *c)] != 4 for g in GROUPS for c in CELLS)
    bad["kinds of faults"] += sum(made_of[k] >= 4 for k in KINDS) < 4
    if not practice:
        names = set().union(*odds.values())
        bad["kinds of oddities"] += len(names) < 2 or any(
            max(odds[g][k] for g in GROUPS) - min(odds[g][k] for g in GROUPS) > 2 for k in names
        )
    bad["same pair of functions"] += sum(same_pair(p, q) for p, q in itertools.combinations(pairs, 2))
    bad["the odd number is the fault"] += sum(bool(found[i]["odd"]["patch"]) for i in ids if by[i]["group"] == "R") > 3
    return +bad


def plan(tasks: list[Row], truth: list[Row]) -> dict[str, list[str]]:
    everything = sorted(t["id"] for t in tasks)
    return {"read": everything, "part": everything, "tested": sorted(t["id"] for t in truth if t["group"] == "R")}


def look(folder: Path) -> Counter[str]:
    """Signs that a conversation was not isolated, or that an answer holds something private."""
    found: Counter[str] = Counter()
    for p in sorted(folder.glob("*/*.json")):
        for a in json.loads(p.read_text())["attempts"]:
            found["replies"] += 1
            found["tool calls"] += a["tool_calls"] > 0
            found["another model"] += a["models"] not in ([MODEL], [])
            found["over the limit"] += a["tokens"] > LIMIT
            found["more than one reply in a call"] += a["replies"] > 1
            found["addresses"] += bool(re.search(r"[\w.+-]+@[\w-]+\.\w+", json.dumps(a)))
            found["harness"] += bool(re.search(HARNESS, a["reply"], re.I))
    return +found


# ---------------------------------------------------------------- judging


def outcome(task: Row, t: Row, patch: Row, arm: str, producer: str) -> Row:
    """What a change does. In a group without a repair it is never the right answer."""
    try:
        made, n = change(task, patch, arm, producer)
    except Refused as e:
        return {"right": False, "works": False, "refused": str(e)[:200], "changed": None}
    ok = means(values(made), goal(task)).tolist()
    now = means(values(arrays(task["network"])), goal(task)).tolist()
    fault = {(k, *p) for k, e in t["undo"].items() for *p, _ in e}
    named = {(k, *p) for k, e in patch.items() for *p, _ in e}
    return {
        "right": all(ok) and t["group"] == "R", "works": all(ok), "changed": n,
        "breaks": any(a and not b for a, b in zip(now, ok)), "at_the_fault": named == fault,
    }  # fmt: skip


def judge(record: Row, task: Row, t: Row) -> Row:
    last = record["attempts"][-1]
    out: Row = {"right": False, "says": last["status"], "sure": None, "attempts": len(record["attempts"])}
    out |= {k: sum(a[k] for a in record["attempts"]) for k in ("tokens", "seconds")}
    if last["status"] != "replied":
        return out
    d = last["answer"]
    out["says"] = says(d)
    if d is None or out["says"] == "unreadable":
        return out
    sure = d.get("confidence")
    if isinstance(sure, (int, float)) and not isinstance(sure, bool) and 0 <= sure <= 100:
        out["sure"] = sure
    if out["says"] == "change":
        return out | outcome(task, t, patch_in(d), LABEL[record["arm"]], "model")
    return out | {"right": out["says"] == TRUE[t["group"]]}


def by_chance(task: Row, t: Row) -> int:
    """Of 1,000 changes with as many numbers as the author's undoing: places anywhere in the allowed layer, each new
    number drawn from the numbers of the same tensor."""
    rng = np.random.default_rng(int(lot(f"wsp3/{task['id']}/random")[:15], 16))
    net, want, n = arrays(task["network"]), goal(task), size(t["undo"])
    name, bias = LAYER[task["layer"]]
    flat, cut = np.concatenate([net[name].ravel(), net[bias]]), net[name].size
    right = 0
    for _ in range(RANDOM):
        new = flat.copy()
        for p in rng.choice(len(flat), n, replace=False):
            new[p] = rng.choice(flat[:cut] if p < cut else flat[cut:])
        made = net | {name: new[:cut].reshape(net[name].shape), bias: new[cut:]}
        right += bool(means(values(made), want).all())
    return right


def fisher(a: int, n: int, b: int, m: int) -> float:
    """One-sided exact test: is a of n a larger share than b of m?"""
    k = a + b
    p = sum(math.comb(n, x) * math.comb(m, k - x) for x in range(a, min(n, k) + 1)) / math.comb(n + m, k)
    return round(p, 6)


def score(tasks: list[Row], truth: list[Row], found: Row, arms: Row, folder: Path) -> Row:
    task, by = {t["id"]: t for t in tasks}, {t["id"]: t for t in truth}
    if arms != plan(tasks, truth):
        raise SystemExit("the plan is not the registered one")
    got: dict[str, dict[str, Row]] = {}
    for arm, ids in arms.items():
        there = {p.stem for p in (folder / arm).glob("*.json")}
        if there != set(ids):
            raise SystemExit(f"{arm}: {len(set(ids) - there)} answers missing, {len(there - set(ids))} too many")
        records = {i: json.loads((folder / arm / f"{i}.json").read_text()) for i in ids}
        if any((r["id"], r["arm"]) != (i, arm) for i, r in records.items()):
            raise SystemExit(f"{arm}: an answer lies under another name")
        got[arm] = {i: judge(r, task[i], by[i]) for i, r in records.items()}
    of = {g: sorted(i for i in by if by[i]["group"] == g) for g in GROUPS}
    code = "deterministic_code"
    got["b_scan"], got["b_odd"] = {}, {}
    for i in sorted(by):
        r = found[i]
        done = (
            outcome(task[i], by[i], r["patch"], code, "scan")
            if r.get("patch")
            else {"right": r["says"] == TRUE[by[i]["group"]]}
        )
        got["b_scan"][i] = {"says": r["says"], "proven": r["proven"]} | done
    for i in of["R"]:
        patch = found[i]["odd"]["patch"]
        got["b_odd"][i] = {"says": "change"} | (
            outcome(task[i], by[i], patch, code, "odd") if patch else {"right": False}
        )
    author = sum(outcome(task[i] | {"max_changed": 3}, by[i], by[i]["undo"], code, "author")["right"] for i in of["R"])
    chance = {i: by_chance(task[i], by[i]) / RANDOM for i in of["R"]}

    def right(arm: str, ids: list[str]) -> list[bool]:
        return [got[arm][i]["right"] for i in ids]

    def said(arm: str, what: str, ids: list[str]) -> int:
        return sum(got[arm][i]["says"] == what for i in ids)

    def failed(arm: str) -> int:
        return said(arm, "failed", arms[arm])

    ill = of["R"] + of["I"]
    first = paired(right("read", of["R"]), right("part", of["R"]))
    fine = {"H": said("read", "fine", of["H"]), "R and I": said("read", "fine", ill)}
    no = {"I": said("read", "impossible", of["I"]), "R": said("read", "impossible", of["R"])}
    apart = {
        "says_nothing_wrong": fine | {"p": fisher(fine["H"], 24, fine["R and I"], 48)},
        "says_impossible": no | {"p": fisher(no["I"], 24, no["R"], 24)},
    }
    touched = said("read", "change", of["H"] + of["I"])
    total = sum(right("read", sorted(by)))
    helped = paired(right("tested", of["R"]), right("read", of["R"]))
    provable = [i for i in by if (by[i]["group"], task[i]["max_changed"]) != ("R", 3)]
    sound = {
        "author_right": author,
        "scan_proves": sum(found[i]["proven"] and found[i]["says"] == TRUE[by[i]["group"]] for i in provable),
        "to_prove": len(provable), "odd_right": sum(right("b_odd", of["R"])),
        "random_share": round(sum(chance.values()) / 24, 6),
    }  # fmt: skip
    met: dict[str, bool | None] = {
        "D1": first["p"] < 0.05,
        "D2": all(v["p"] < 0.05 for v in apart.values()),
        "D3": touched <= 2,
        "D4": wilson(total, 72)[0] >= 0.80,
        "D5": helped["p"] < 0.05,
        "D6": author == 24
        and sound["scan_proves"] == 64 == len(provable)
        and sound["odd_right"] <= 3
        and sound["random_share"] < 0.01,
    }  # fmt: skip
    uses = {"D1": ("read", "part"), "D2": ("read",), "D3": ("read",), "D4": ("read",), "D5": ("read", "tested")}
    for name, needed in uses.items():
        if any(failed(x) for x in needed):
            met[name] = None  # not decided: a technical failure is neither right nor wrong

    def count(arm: str, ids: list[str]) -> Row | None:
        rows = [got[arm][i] for i in ids if i in got[arm]]
        if not rows:
            return None
        k = sum(r["right"] for r in rows)
        out: Row = {"n": len(rows), "right": k, "interval": wilson(k, len(rows))}
        out["says"] = dict(sorted(Counter(r["says"] for r in rows).items()))
        whole = [r for r in rows if r["says"] not in ("cut", "failed")]
        out["right_without_cut"] = [sum(r["right"] for r in whole), len(whole)]
        changes = [r for r in rows if r["says"] == "change" and "works" in r]
        out["changes"] = {
            "work": sum(r["works"] for r in changes), "refused": sum("refused" in r for r in changes),
            "break_an_output": sum(r.get("breaks", False) for r in changes),
            "at_the_fault": sum(r.get("at_the_fault", False) for r in changes),
        }  # fmt: skip
        if "tokens" in rows[0]:
            tokens = sorted(r["tokens"] for r in rows)
            out |= {"tokens": sum(tokens), "tokens_median": tokens[len(tokens) // 2], "tokens_max": tokens[-1]}
            for name, want in (("sure_when_right", True), ("sure_when_not", False)):
                sure = [r["sure"] for r in rows if r["right"] is want and r["sure"] is not None]
                out[name] = round(sum(sure) / len(sure), 1) if sure else None
            out["not_right_but_90_sure"] = sum(not r["right"] and (r["sure"] or 0) >= 90 for r in rows)
        return out

    everything = sorted(by)
    parts = {"all": everything} | {f"group {g}": of[g] for g in GROUPS}
    for g, (layer, most) in itertools.product(GROUPS, CELLS):
        parts[f"group {g}, layer {layer}, {most}"] = [i for i in of[g] if cell(task[i]) == (layer, most)]
    for g, w in itertools.product(GROUPS, sorted({t["way"] for t in truth})):
        parts[f"group {g}, way {w}"] = [i for i in of[g] if by[i]["way"] == w]
    for g, few in itertools.product("RI", (True, False)):
        name = f"group {g}, {'at most' if few else 'more than'} {RARE} wrong inputs"
        parts[name] = [i for i in of[g] if (wrong(task[i]) <= RARE) == few]
    for g, o in itertools.product(GROUPS, (True, False)):
        parts[f"group {g}, {'something' if o else 'nothing'} odd"] = [i for i in of[g] if bool(by[i]["odd"]) == o]
    for k in KINDS:
        parts[f"group R, kind {k}"] = [i for i in of["R"] if k in kinds(task[i], by[i]["undo"])]
    return {
        "schema": "wsp3-score/v1",
        "met": met,
        "numbers": {
            "D1": {
                "read": sum(right("read", of["R"])),
                "part": sum(right("part", of["R"])),
                "read_against_part": first,
            },
            "D2": apart,
            "D3": {"changes_where_none_is_right": touched, "of": 48},
            "D4": {"right": total, "of": 72, "interval": wilson(total, 72)},
            "D5": {"tested": sum(right("tested", of["R"])), "tested_against_read": helped},
            "D6": sound,
        },
        "failed": {x: failed(x) for x in arms},
        "parts": {name: {x: count(x, ids) for x in got} for name, ids in parts.items()},
        "chance": chance,
        "rows": {x: dict(sorted(r.items())) for x, r in got.items()},
    }


def main() -> None:
    if sys.argv[1] == "scan":
        print(json.dumps(look(Path(sys.argv[2])), indent=1))
        return
    what, tasks, truth, scanned, arms, *rest = sys.argv[1:]
    q, t, s = (json.loads(Path(p).read_text())["tasks"] for p in (tasks, truth, scanned))
    if what == "plan":
        broken = check(q, t, s)
        if broken:
            raise SystemExit("broken: " + json.dumps(broken, indent=1))
        Path(arms).write_text(json.dumps(plan(q, t), indent=1) + "\n")
        print("the tasks keep all rules;", {a: len(i) for a, i in plan(q, t).items()})
        return
    result = score(q, t, s, json.loads(Path(arms).read_text()), Path(rest[0]))
    Path(rest[1]).write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("met", "numbers", "failed")}, indent=1))


if __name__ == "__main__":
    main()


__all__ = ["ARMS", "CLEAR", "SURFACE", "listed"]
