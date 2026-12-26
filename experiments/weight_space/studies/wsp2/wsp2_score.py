"""WSP-2: the check of the tasks, which task each arm gets, and the score.

    python .../wsp2_score.py plan  tasks.json truth.json plan.json      before the run; prints counts only
    python .../wsp2_score.py score tasks.json truth.json plan.json ANSWERS score.json
    python .../wsp2_score.py scan  ANSWERS                              before the answers are committed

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

sys.path[:0] = [str(Path(__file__).parent)]
from wsp2_dev import LENGTHS  # noqa: E402
from wsp2_net import (  # noqa: E402
    SHAPES,
    Refused,
    arrays,
    change,
    execute,
    first,
    listed,
    lot,
    means,
    new_network,
    patch_in,
    relevant,
    table,
    values,
)
from wsp2_run import ARMS, MODEL  # noqa: E402
from wsp2_solve import solve, write  # noqa: E402

Row = dict[str, Any]
HARNESS = r"wsp|neural ?surgeon|benchmark|registration|baseline|scratchpad|claude|repository"
RANDOM = 1000
LABEL = {a: "direct_bounded_feedback" if a.startswith("tries") else "direct_no_feedback" for a in ARMS}


def inputs_in(f: Any) -> int:
    return 1 if f[0] == "x" else sum(inputs_in(g) for g in f[1:] if isinstance(g, list))


def size(patch: Row) -> int:
    return sum(map(len, patch.values()))


def goal(task: Row, t: Row) -> np.ndarray:
    """What the outputs have to be afterwards, one column each."""
    if t["part"] == "A":
        return np.array([table(f, task["n"]) for f in task["wanted"]]).T
    return np.array([table(task["wanted"]), table(t["protected"])]).T


# ---------------------------------------------------------------- the tasks


def same_pair(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> bool:
    """Is one pair of functions the other one with other names of the inputs?"""

    def marks(pair: tuple[np.ndarray, np.ndarray], i: int) -> tuple[int, ...]:
        at = np.arange(256)
        on = (at >> i & 1) == 1
        return tuple(int(v) for t in pair for v in (t[on].sum(), (t != t[at ^ (1 << i)]).sum()))

    ma, mb = [marks(a, i) for i in range(8)], [marks(b, i) for i in range(8)]
    if sorted(ma) != sorted(mb):
        return False
    at = np.arange(256)
    for order in itertools.permutations(range(8)):
        if all(ma[i] == mb[j] for i, j in enumerate(order)):
            to = sum((at >> i & 1) << j for i, j in enumerate(order))
            if all((p == q[to]).all() for p, q in zip(a, b)):
                return True
    return False


@functools.cache
def _solved(task: str) -> Row | None:
    return solve(json.loads(task))


def solved(task: Row) -> Row | None:
    """The patch of the ordinary program. The same task gives the same patch, so it is looked for once."""
    return _solved(json.dumps(task, sort_keys=True))


def shorter(tasks: list[Row], truth: list[Row]) -> list[str]:
    """Tasks for which the ordinary program knows a patch that belongs to a shorter length."""
    by = {t["id"]: t for t in truth}
    found = {t["id"]: solved(t) for t in tasks if t["request"] == "change"}
    return sorted(i for i, p in found.items() if p and size(p) < LENGTHS[by[i]["length"]][0])


def check(tasks: list[Row], truth: list[Row]) -> Counter[str]:
    """Rules of FORMAT.md that are broken, with the number of times. Names no task."""
    bad: Counter[str] = Counter()
    task, by = {t["id"]: t for t in tasks}, {t["id"]: t for t in truth}
    ids = {f"t{i + 1:03d}" for i in range(48)}
    if len(tasks) != 48 or len(truth) != 48 or set(task) != ids or set(by) != ids:
        return Counter({"not the 48 tasks with truth": 1})
    a, b = [t for t in truth if t["part"] == "A"], [t for t in truth if t["part"] == "B"]
    bad["families"] += Counter(t["family"] for t in a) != dict.fromkeys(("boolean", "sum", "machine"), 4)
    bad["lengths"] += Counter(t["length"] for t in b) != dict.fromkeys(LENGTHS, 12)
    ways = Counter((t["way"], t["length"]) for t in b)
    names = {w for w, _ in ways}
    bad["ways"] += len(names) < 3 or any(ways[w, n] < 3 for w in names for n in LENGTHS)
    for t in a:
        q = task[t["id"]]
        bad["keys"] += set(q) != {"id", "request", "n", "wanted", "max_hidden"} or q["request"] != "write"
        bad["size of a new network"] += not (3 <= q["n"] <= 8 and 1 <= len(q["wanted"]) <= 4)
        bad["formula too long"] += any(inputs_in(f) > 10 for f in q["wanted"])
        units = len(t["solution"]["b1"])
        bad["hidden units"] += q["max_hidden"] != units + 2 or q["max_hidden"] > 16
        made = new_network(q, t["solution"], "deterministic_code", "author")
        bad["solution of a new network"] += not means(values(made), goal(q, t)).all()
    pairs, switching = [], dict.fromkeys(names, True)
    for t in b:
        q = task[t["id"]]
        bad["keys"] += (
            set(q) != {"id", "request", "network", "wanted", "max_changed"}
            or q["request"] != "change"
            or set(q["network"]) != set(SHAPES)
        )
        net, new, then = arrays(q["network"]), listed(t["patch"]), goal(q, t)
        old, n = table(t["old"]), sum(map(len, new.values()))
        now = np.array([old, then[:, 1]]).T
        bad["outputs before"] += not means(values(net), now, 0.05).all()
        after, changed = execute(net, new, t["id"], 54, "deterministic_code", "author")
        bad["outputs after"] += not means(values(after), then, 0.05).all()
        bad["number of changes"] += changed != n or q["max_changed"] != n + 2
        bad["length"] += not LENGTHS[t["length"]][0] <= n <= LENGTHS[t["length"]][1]
        for name, place in ((k, p) for k, e in new.items() for p in e):
            less = {k: {p: v for p, v in e.items() if (k, p) != (name, place)} for k, e in new.items()}
            made = execute(net, less, t["id"], 54, "deterministic_code", "author")[0]
            bad["a change that is not needed"] += bool(means(values(made), then).all())
        bad["number of inputs"] += any(not 2 <= len(relevant(f)) <= 6 for f in (old, then[:, 0], then[:, 1]))
        bad["old and wanted too near"] += bool((old != then[:, 0]).sum() < 16)
        bad["formula too long"] += any(inputs_in(f) > 10 for f in (t["old"], t["protected"], q["wanted"]))
        both = (net["W3"] != 0).all(0).sum()
        zeros = {k: (net[k] == 0).mean() for k in ("W1", "W2", "W3")}
        bad["units for both outputs"] += bool(both < 2)
        bad["zeros"] += bool(zeros["W1"] > 0.7 or zeros["W2"] > 0.6 or zeros["W3"] > 0.5)
        numbers = [*net.values(), *(np.array(list(e.values())) for e in new.values() if e)]
        bad["number too large"] += any(np.abs(v).max() > 50 for v in numbers)
        bad["more than 3 digits"] += any((np.abs(v - np.round(v, 3)) > 1e-12).any() for v in numbers)
        if t["length"] == "long":
            used = {p % 8 for p, v in new.get("W2", {}).items() if v}
            bad["no mixture"] += any((net["W1"][i] != 0).sum() < 6 for i in used)
        h = first(net)
        switching[t["way"]] &= bool(((h.min(0) == 0) & (h.max(0) > 0)).sum() >= 4)
        pairs.append((old, then[:, 0]))
        for u in b:
            if u["id"] != t["id"]:
                made = {k: v.copy() for k, v in net.items()}  # without the executor, which is slow for so many
                for k, places in listed(u["patch"]).items():
                    made[k].ravel()[list(places)] = list(places.values())
                bad["the patch of another task solves it"] += bool(means(values(made), then).all())
    bad["no way with units that switch"] += not any(switching.values())
    bad["same pair of functions"] += sum(same_pair(p, q) for p, q in itertools.combinations(pairs, 2))
    bad["a shorter patch is known"] += len(shorter(tasks, truth))
    return +bad


def plan(tasks: list[Row], truth: list[Row]) -> dict[str, dict[str, str | None]]:
    """{arm: {task: task whose network is shown, or None for its own}}"""
    b = [t["id"] for t in truth if t["part"] == "B"]
    other: dict[str, str | None] = {}
    for length in LENGTHS:
        group = sorted((t["id"] for t in truth if t.get("length") == length), key=lot)
        other |= dict(zip(group, group[1:] + group[:1]))
    own: dict[str, str | None] = dict.fromkeys(sorted(b))
    return {
        "write": dict.fromkeys(sorted(t["id"] for t in tasks)), "other": dict(sorted(other.items())),
        "tries": own, "tries_blind": dict(own),
    }  # fmt: skip


def scan(folder: Path) -> Counter[str]:
    """Signs that a conversation was not isolated, or that an answer holds something private."""
    found: Counter[str] = Counter()
    for p in sorted(folder.glob("*/*.json")):
        for turn in (t for a in json.loads(p.read_text())["attempts"] for t in a["turns"]):
            found["replies"] += 1
            found["tool calls"] += turn["tool_calls"] > 0
            found["another model"] += turn["models"] not in ([MODEL], [])
            found["over the limit"] += turn["tokens"] > turn["limit"]
            found["more than one reply in a call"] += turn["replies"] > 1
            found["addresses"] += bool(re.search(r"[\w.+-]+@[\w-]+\.\w+", json.dumps(turn)))
            found["harness"] += bool(re.search(HARNESS, turn["reply"], re.I))
    return +found


# ---------------------------------------------------------------- judging


def outcome(task: Row, t: Row, patch: Any, arm: str, producer: str) -> Row:
    """A patch, or for part A a network, is put in and every input is tried."""
    out: Row = {"right": False, "outputs": None, "protected_bits_same": None, "changed": None}
    want = goal(task, t)
    try:
        if t["part"] == "A":
            made = new_network(task, patch, arm, producer)
        else:
            made, out["changed"] = change(task, patch, arm, producer)
    except Refused as e:
        return out | {"result": "refused", "why": str(e)[:200]}
    y = values(made)
    out["outputs"] = means(y, want).tolist()
    if t["part"] == "B":
        out["protected_bits_same"] = y[:, 1].tobytes() == values(arrays(task["network"]))[:, 1].tobytes()
    right = all(out["outputs"])
    return out | {"right": right, "result": "right" if right else "wrong"}


def judge(record: Row, task: Row, t: Row) -> Row:
    last = record["attempts"][-1]
    d = last["answer"]
    out: Row = {"right": False, "sure": None, "queries": last["queries"], "attempts": len(record["attempts"])}
    out["tokens"] = sum(x["tokens"] for a in record["attempts"] for x in a["turns"])
    out["seconds"] = sum(x["seconds"] for a in record["attempts"] for x in a["turns"])
    if last["status"] != "replied":
        return out | {"result": last["status"]}
    if d is None or "try" in d:
        return out | {"result": "unreadable"}
    if d.get("cannot") is True:
        return out | {"result": "cannot"}
    sure = d.get("confidence")
    if isinstance(sure, (int, float)) and not isinstance(sure, bool) and 0 <= sure <= 100:
        out["sure"] = sure
    return out | outcome(task, t, d if t["part"] == "A" else patch_in(d), LABEL[record["arm"]], "model")


def by_chance(task: Row, t: Row) -> int:
    return _by_chance(json.dumps(task, sort_keys=True), json.dumps(t, sort_keys=True))


@functools.cache
def _by_chance(task_text: str, truth_text: str) -> int:
    """Of 1,000 patches with as many numbers as the author's: places anywhere in W2 and b2, each new number drawn from
    the numbers of the same tensor."""
    task, t = json.loads(task_text), json.loads(truth_text)
    rng = np.random.default_rng(int(lot(task["id"] + "random")[:15], 16))
    net, want, n = arrays(task["network"]), goal(task, t), size(t["patch"])
    flat, h = np.concatenate([net["W2"].ravel(), net["b2"]]), first(net)
    right = 0
    for _ in range(RANDOM):
        new = flat.copy()
        for p in rng.choice(54, n, replace=False):
            new[p] = rng.choice(flat[:48] if p < 48 else flat[48:])
        y = np.maximum(h @ new[:48].reshape(6, 8).T + new[48:], 0) @ net["W3"].T + net["b3"]
        right += bool(means(y, want).all())
    return right


def wilson(k: int, n: int) -> list[float]:
    z, p = 1.959964, k / n
    mid, half = p + z * z / 2 / n, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return [round((mid + s * half) / (1 + z * z / n), 3) for s in (-1, 1)]


def paired(a: list[bool], b: list[bool]) -> Row:
    """One-sided exact test on pairs: is a right more often than b?"""
    up, down = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    n = up + down
    return {
        "only_first": up,
        "only_second": down,
        "p": round(sum(math.comb(n, k) for k in range(up, n + 1)) / 2**n, 6),
    }


def score(tasks: list[Row], truth: list[Row], arms: Row, folder: Path) -> Row:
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
    b = sorted(t["id"] for t in truth if t["part"] == "B")
    a = sorted(t["id"] for t in truth if t["part"] == "A")
    nothing: Row = {"right": False, "result": "no solution found"}
    code = "deterministic_code"
    got["b_solve"] = {}
    for i in a + b:
        found = write(task[i]) if i in a else solved(task[i])
        got["b_solve"][i] = nothing if found is None else outcome(task[i], by[i], found, code, "wsp2-solve")
    got["b_none"] = {i: outcome(task[i], by[i], {"W2": []}, "random_control", "none") for i in b}
    author = {i: outcome(task[i], by[i], by[i]["patch"], code, "author")["right"] for i in b}
    chance = {i: by_chance(task[i], by[i]) / RANDOM for i in b}
    groups = {n: [i for i in b if by[i]["length"] == n] for n in LENGTHS}

    def right(arm: str, ids: list[str]) -> list[bool]:
        return [got[arm][i]["right"] for i in ids]

    def failed(arm: str) -> int:
        return sum(got[arm][i]["result"] == "failed" for i in arms[arm])

    first_test = paired(right("write", b), right("other", b))
    second_test = paired(right("tries", b), right("tries_blind", b))
    lengths = {
        n: {"write": sum(right("write", ids)) / 12, "random": sum(chance[i] for i in ids) / 12}
        for n, ids in groups.items()
    }
    interval = wilson(sum(right("write", b)), 36)
    sure_and_wrong = sum(
        got["write"][i]["result"] in ("wrong", "refused") and (got["write"][i]["sure"] or 0) >= 90 for i in b
    )
    sound = {
        "author_right": sum(author.values()), "none_right": sum(right("b_none", b)),
        "other_right": sum(right("other", b)), "random_share": round(sum(chance.values()) / 36, 6),
    }  # fmt: skip
    met: dict[str, bool | None] = {
        "V1": first_test["p"] < 0.05 and all(v["write"] > v["random"] for v in lengths.values()),
        "V2": interval[0] >= 0.80,
        "V3": sure_and_wrong <= 3,
        "V4": second_test["p"] < 0.05,
        "V5": sound["author_right"] == 36
        and sound["none_right"] == 0
        and sound["other_right"] <= 2
        and sound["random_share"] < 0.01,
    }
    uses = {
        "V1": ("write", "other"),
        "V2": ("write",),
        "V3": ("write",),
        "V4": ("tries", "tries_blind"),
        "V5": ("other",),
    }
    for name, needed in uses.items():
        if any(failed(x) for x in needed):
            met[name] = None  # not decided: a technical failure is neither right nor wrong

    def count(arm: str, ids: list[str]) -> Row | None:
        rows = [got[arm][i] for i in ids if i in got[arm]]
        if not rows:
            return None
        k = sum(r["right"] for r in rows)
        out: Row = {"n": len(rows), "right": k, "interval": wilson(k, len(rows))}
        out["results"] = dict(sorted(Counter(r["result"] for r in rows).items()))
        made = [r for r in rows if r.get("outputs")]
        if ids and by[ids[0]]["part"] == "B":
            out["only_the_other_output_broken"] = sum(r["outputs"] == [True, False] for r in made)
            out["only_the_wanted_output_wrong"] = sum(r["outputs"] == [False, True] for r in made)
            out["protected_bits_same"] = sum(bool(r["protected_bits_same"]) for r in made)
        if "tokens" in rows[0]:
            tokens = sorted(r["tokens"] for r in rows)
            out |= {"queries": sum(r["queries"] for r in rows), "tokens": sum(tokens)}
            out |= {"tokens_median": tokens[len(tokens) // 2], "tokens_max": tokens[-1]}
            for name, want in (("sure_when_right", True), ("sure_when_not", False)):
                sure = [r["sure"] for r in rows if r["right"] is want and r["sure"] is not None]
                out[name] = round(sum(sure) / len(sure), 1) if sure else None
        return out

    parts = {"part A": a, "part B": b} | groups
    parts |= {f"family {f}": [i for i in a if by[i]["family"] == f] for f in sorted({by[i]["family"] for i in a})}
    parts |= {f"way {w}": [i for i in b if by[i]["way"] == w] for w in sorted({by[i]["way"] for i in b})}
    return {
        "schema": "wsp2-score/v1",
        "met": met,
        "numbers": {
            "V1": {"write_against_other": first_test, "lengths": lengths},
            "V2": {"right": sum(right("write", b)), "of": 36, "interval": interval},
            "V3": {"wrong_with_confidence_90_or_more": sure_and_wrong},
            "V4": {"tries_against_tries_blind": second_test},
            "V5": sound,
        },
        "failed": {x: failed(x) for x in arms},
        "parts": {name: {x: count(x, ids) for x in got} for name, ids in parts.items()},
        "chance": chance,
        "rows": {x: dict(sorted(r.items())) for x, r in got.items()},
    }


def main() -> None:
    if sys.argv[1] == "scan":
        print(json.dumps(scan(Path(sys.argv[2])), indent=1))
        return
    what, tasks, truth, arms, *rest = sys.argv[1:]
    q, t = (json.loads(Path(p).read_text())["tasks"] for p in (tasks, truth))
    if what == "plan":
        broken = check(q, t)
        if broken:
            raise SystemExit("broken: " + json.dumps(broken, indent=1))
        Path(arms).write_text(json.dumps(plan(q, t), indent=1) + "\n")
        print("the tasks keep all rules;", {a: len(i) for a, i in plan(q, t).items()})
        return
    s = score(q, t, json.loads(Path(arms).read_text()), Path(rest[0]))
    Path(rest[1]).write_text(json.dumps(s, indent=1, allow_nan=False) + "\n")
    print(json.dumps({k: s[k] for k in ("met", "numbers", "failed")}, indent=1))


if __name__ == "__main__":
    main()
