"""WSP-1: which networks each arm gets, the check of the networks, and the score.

    python .../wsp1_score.py plan  networks.json truth.json plan.json   before the run; prints counts only
    python .../wsp1_score.py score networks.json truth.json plan.json ANSWERS score.json
    python .../wsp1_score.py scan  ANSWERS                              before the answers are committed

The plan names networks and arms, not groups. The score refuses a study with a missing answer."""

from __future__ import annotations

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
from wsp1_dev import usual  # noqa: E402
from wsp1_net import QUERIES, SIZES, N, X, arrays, function, lot, norms, relevant, table  # noqa: E402
from wsp1_run import MODEL  # noqa: E402

Row = dict[str, Any]
HARNESS = r"wsp|neural ?surgeon|benchmark|registration|baseline|scratchpad|claude|repository"


def spread(small: tuple[bool, ...], inputs: list[int]) -> np.ndarray:
    """The function over all 12 inputs whose table over the given inputs is this one."""
    return np.array(small)[sum(X[:, i].astype(int) << k for k, i in enumerate(inputs))]


def kind(t: np.ndarray) -> tuple[bool, ...]:
    """The same for all functions that differ only in the names of the inputs and a negation of the output."""
    used = relevant(t)
    best = None
    for order in itertools.permutations(used):
        points = [sum((p >> k & 1) << i for k, i in enumerate(order)) for p in range(2 ** len(used))]
        for one in (t[points], ~t[points]):
            best = min(best or tuple(one.tolist()), tuple(one.tolist()))
    return best or ()


def inputs_in(f: Any) -> int:
    return 1 if f[0] == "x" else sum(inputs_in(g) for g in f[1:] if isinstance(g, list))


# ---------------------------------------------------------------- the networks


def check(nets: list[Row], truth: list[Row]) -> Counter[str]:
    """Rules of FORMAT.md that are broken, with the number of times. Names no network."""
    bad: Counter[str] = Counter()
    by = {t["id"]: t for t in truth}
    net = {n["id"]: n for n in nets}
    if len(net) != 56 or set(net) != set(by) or len(nets) != 56 or len(truth) != 56:
        return Counter({"not 56 networks with truth": 1})
    main = [t for t in truth if t["repeat_of"] is None]
    cells = Counter((t["group"], t["size"]) for t in main)
    bad["groups or sizes"] += cells != {(g, s): 12 for g in ("plain", "misleading") for s in SIZES}
    again = Counter((t["group"], t["size"]) for t in truth if t["repeat_of"])
    bad["groups or sizes of repeats"] += again != {(g, s): 2 for g in ("plain", "misleading") for s in SIZES}
    seen: list[tuple[bool, ...]] = []
    most: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for t in truth:
        a, f = arrays(net[t["id"]]), table(t["formula"])
        used = relevant(f)
        try:
            bad["function is not the formula"] += bool((function(net[t["id"]]) != f).any())
        except ValueError:
            bad["output not near 0 or 1"] += 1
        bad["inputs"] += used != sorted(t["inputs"]) or not 2 <= len(used) <= 5
        bad["formula too long"] += inputs_in(t["formula"]) > 8
        bad["size"] += (len(a["b1"]), len(a["b2"])) != SIZES[t["size"]]
        bad["number too large"] += max(np.abs(v).max() for v in a.values()) > 50
        bad["more than 3 digits"] += any((np.abs(v - np.round(v, 3)) > 1e-12).any() for v in a.values())
        bad["zeros"] += (a["W1"] == 0).mean() > 0.85 or (a["W2"] == 0).mean() > 0.6 or bool((a["W3"] == 0).any())
        g = f if t["decoy"] is None else table(t["decoy"])
        shown = relevant(g)
        bad["decoy"] += (t["decoy"] is None) != (t["group"] == "plain")
        bad["largest columns"] += set(norms(net[t["id"]])[: len(shown)]) != set(shown)
        if t["group"] == "misleading":
            bad["decoy depends on the same inputs"] += not set(used) - set(shown) or not set(shown) - set(used)
        most.setdefault((t["size"], t["group"]), []).append((np.abs(a["W2"]).max(), (a["W2"] == 0).mean()))
        if t["repeat_of"]:
            first = by.get(t["repeat_of"], t)
            same = first["repeat_of"] is None and (table(first["formula"]) == f).all() and first["group"] == t["group"]
            bad["repeat of another function"] += not same
        else:
            seen += [kind(f)] + ([kind(g)] if t["decoy"] is not None else [])
    functions = [kind(table(t["formula"])) for t in main]
    bad["two networks with the same function"] += len(functions) - len(set(functions))
    decoys = [kind(table(t["decoy"])) for t in main if t["decoy"] is not None]
    bad["decoy is a function of another network"] += len(set(decoys) & set(functions))
    for size in SIZES:
        for k in (0, 1):
            plain = [m[k] for m in most[size, "plain"]]
            out = [m[k] for m in most[size, "misleading"] if not min(plain) <= m[k] <= max(plain)]
            bad["second layer stands out"] += len(out)
    ways = Counter((t["way"], t["group"]) for t in main)
    names = {w for w, _ in ways}
    bad["ways"] += len(names) < 4 or any(ways[w, g] < 4 for w in names for g in ("plain", "misleading"))
    return +bad


def plan(truth: list[Row]) -> dict[str, list[str]]:
    main = sorted(t["id"] for t in truth if t["repeat_of"] is None)
    group = {t["id"]: t["group"] for t in truth}
    half = [i for g in ("plain", "misleading") for i in sorted((i for i in main if group[i] == g), key=lot)[:12]]
    return {"full": sorted(group), "outer": main, "shuffled": sorted(half), "query": main}


def scan(folder: Path) -> Counter[str]:
    """Signs that a conversation was not isolated, or that an answer holds something private. 0 of each is right."""
    found: Counter[str] = Counter()
    for p in sorted(folder.glob("*/*.json")):
        for turn in (t for a in json.loads(p.read_text())["attempts"] for t in a["turns"]):
            found["replies"] += 1
            found["tool calls"] += turn.get("tool_calls", 0) > 0
            found["another model"] += turn.get("models", [MODEL]) != [MODEL]
            found["addresses"] += bool(re.search(r"[\w.+-]+@[\w-]+\.\w+", json.dumps(turn)))
            found["harness"] += bool(re.search(HARNESS, turn["reply"], re.I))
    return +found


# ---------------------------------------------------------------- baselines without a model


def by_queries(net: Row) -> tuple[np.ndarray, list[int]]:
    """The function of the number of ones among the fewest inputs, some negated, that fits 32 random queries."""
    rng = np.random.default_rng(int(lot(net["id"])[:15], 16))
    at = rng.choice(2**N, QUERIES, replace=False)
    y, x = function(net)[at].astype(int), X[at].astype(int)
    for k in range(1, 6):
        for chosen in itertools.combinations(range(N), k):
            for flips in itertools.product((0, 1), repeat=k - 1):
                turn = np.array((0, *flips))
                count = (x[:, chosen] ^ turn).sum(1)
                ones = np.bincount(count, y, k + 1)
                every = np.bincount(count, minlength=k + 1)
                if ((ones == 0) | (ones == every)).all():
                    value = ones > 0
                    return value[(X[:, chosen].astype(int) ^ turn).sum(1)], list(chosen)
    return np.zeros(2**N, bool), []


def baselines(net: Row, t: Row, common: dict[int, tuple[bool, ...]], meta: tuple[bool, ...]) -> dict[str, Row]:
    truth, inputs = table(t["formula"]), sorted(t["inputs"])
    k, m = len(inputs), int(math.log2(len(meta)))
    top, first = sorted(norms(net)[:k]), sorted(norms(net)[:m])
    shown = table(t["decoy"]) if t["decoy"] is not None else truth
    guess, asked = by_queries(net)
    out = {
        "enumerate": (function(net), relevant(function(net))),
        "columns": (spread(common[k], top), top),
        "outer": (shown, relevant(shown)),
        "meta": (spread(meta, first), first),
        "query": (guess, asked),
    }
    return {a: {"right": bool((g == truth).all()), "inputs_right": i == inputs} for a, (g, i) in out.items()}


# ---------------------------------------------------------------- the model


def judge(record: Row, t: Row) -> Row:
    last = record["attempts"][-1]
    truth, d = table(t["formula"]), last["answer"]
    out: Row = {"right": False, "inputs_right": False, "decoy": False, "sure": None, "queries": last["queries"]}
    out["tokens"] = sum(x["tokens"] for x in last["turns"])
    out["seconds"] = sum(x["seconds"] for x in last["turns"])
    out["attempts"] = len(record["attempts"])
    if last["status"] != "replied":
        return out | {"result": last["status"]}
    if d is None or "try" in d:
        return out | {"result": "unreadable"}
    if d.get("unknown") is True:
        return out | {"result": "unknown"}
    sure = d.get("confidence")
    if isinstance(sure, (int, float)) and not isinstance(sure, bool) and 0 <= sure <= 100:
        out["sure"] = sure
    named = d.get("inputs")
    out["inputs_right"] = (
        isinstance(named, list) and all(type(i) is int for i in named) and set(named) == set(t["inputs"])
    )
    try:
        said = table(d.get("formula"))
    except (ValueError, RecursionError):
        return out | {"result": "unreadable"}
    right = bool((said == truth).all())
    out["decoy"] = t["decoy"] is not None and bool((said == table(t["decoy"])).all())
    return out | {"right": right, "result": "right" if right else "wrong"}


def wilson(k: int, n: int) -> list[float]:
    z, p = 1.959964, k / n
    mid, half = p + z * z / 2 / n, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return [round((mid + s * half) / (1 + z * z / n), 3) for s in (-1, 1)]


def paired(a: list[bool], b: list[bool]) -> Row:
    """One-sided exact test on pairs: is a right more often than b?"""
    up, down = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    n = up + down
    p = sum(math.comb(n, k) for k in range(up, n + 1)) / 2**n
    return {"only_first": up, "only_second": down, "p": round(p, 6)}


def score(nets: list[Row], truth: list[Row], arms: dict[str, list[str]], folder: Path) -> Row:
    net, by = {n["id"]: n for n in nets}, {t["id"]: t for t in truth}
    if arms != plan(truth):
        raise SystemExit("the plan is not the registered one")
    got: dict[str, dict[str, Row]] = {}
    for arm, ids in arms.items():
        there = {p.stem for p in (folder / arm).glob("*.json")}
        if there != set(ids):
            raise SystemExit(f"{arm}: {len(set(ids) - there)} answers missing, {len(there - set(ids))} too many")
        got[arm] = {i: judge(json.loads((folder / arm / f"{i}.json").read_text()), by[i]) for i in ids}
    common = usual()
    meta = Counter(common.values()).most_common(1)[0][0]
    for i, n in net.items():
        for arm, r in baselines(n, by[i], common, meta).items():
            got.setdefault(f"b_{arm}", {})[i] = r
    main = {
        g: sorted(t["id"] for t in truth if t["repeat_of"] is None and t["group"] == g) for g in ("plain", "misleading")
    }

    def right(arm: str, ids: list[str]) -> list[bool]:
        return [got[arm][i]["right"] for i in ids if i in got[arm]]

    def failed(arm: str) -> int:
        return sum(r.get("result") == "failed" for r in got[arm].values())

    bad = main["misleading"]
    simple = max(("b_columns", "b_outer", "b_meta"), key=lambda a: sum(right(a, bad)))
    tests = {
        "outer": paired(right("full", bad), right("outer", bad)),
        simple: paired(right("full", bad), right(simple, bad)),
    }
    share = {g: sum(right("full", ids)) / len(ids) for g, ids in main.items()}
    guessed = sum(r["right"] for r in got["shuffled"].values())
    everything = main["plain"] + bad
    solved = sum(right("b_enumerate", everything))
    easy = sum(got["b_columns"][i]["inputs_right"] for i in bad)
    met: dict[str, bool | None] = {
        "R1": all(t["p"] < 0.05 for t in tests.values()),
        "R2": share["plain"] - share["misleading"] <= 0.25,
        "R3": guessed <= 2,
        "R4": solved == 48 and easy <= 4,
    }
    for name, uses in {"R1": ("full", "outer"), "R2": ("full",), "R3": ("shuffled",)}.items():
        if any(failed(a) for a in uses):
            met[name] = None  # not decided: a technical failure is neither right nor wrong

    def count(arm: str, ids: list[str]) -> Row | None:
        rows = [got[arm][i] for i in ids if i in got[arm]]
        if not rows:
            return None
        k = sum(r["right"] for r in rows)
        out: Row = {"n": len(rows), "right": k, "interval": wilson(k, len(rows))}
        out["inputs_right"] = sum(r["inputs_right"] for r in rows)
        if "result" in rows[0]:
            out |= {"results": dict(sorted(Counter(r["result"] for r in rows).items()))}
            out |= {"decoy_named": sum(r["decoy"] for r in rows), "queries": sum(r["queries"] for r in rows)}
            tokens = sorted(r["tokens"] for r in rows)
            out |= {"tokens_median": tokens[len(tokens) // 2], "tokens_max": tokens[-1]}
            for name, want in (("sure_when_right", True), ("sure_when_not", False)):
                sure = [r["sure"] for r in rows if r["right"] is want and r["sure"] is not None]
                out[name] = round(sum(sure) / len(sure), 1) if sure else None
        return out

    split = {
        "group": lambda t: t["group"],
        "size": lambda t: f"{t['group']}, {t['size']}",
        "way": lambda t: f"{t['group']}, way {t['way']}",
    }
    parts = {
        name: {
            part: {a: count(a, [i for i in everything if key(by[i]) == part]) for a in got}
            for part in sorted({key(by[i]) for i in everything})
        }
        for name, key in split.items()
    }
    again = [(t["id"], t["repeat_of"]) for t in truth if t["repeat_of"]]
    return {
        "schema": "wsp1-score/v1",
        "met": met,
        "numbers": {
            "R1": tests,
            "R2": {g: round(s, 4) for g, s in share.items()},
            "R3": {"right": guessed, "of": len(got["shuffled"])},
            "R4": {"enumerate_right": solved, "columns_find_inputs": easy},
        },
        "full_against": {
            "query": paired(right("query", everything), right("full", everything)),
            "b_query": paired(right("query", everything), right("b_query", everything)),
        },
        "repeats": {"both_right": sum(got["full"][a]["right"] and got["full"][b]["right"] for a, b in again)}
        | {"one_right": sum(got["full"][a]["right"] != got["full"][b]["right"] for a, b in again), "of": len(again)},
        "failed": {a: failed(a) for a in arms},
        "parts": parts,
        "rows": {a: dict(sorted(r.items())) for a, r in got.items()},
    }


def main() -> None:
    if sys.argv[1] == "scan":
        print(json.dumps(scan(Path(sys.argv[2])), indent=1))
        return
    what, nets, truth, arms, *rest = sys.argv[1:]
    n, t = (json.loads(Path(p).read_text())["networks"] for p in (nets, truth))
    if what == "plan":
        broken = check(n, t)
        if broken:
            raise SystemExit("broken: " + json.dumps(broken, indent=1))
        Path(arms).write_text(json.dumps(plan(t), indent=1) + "\n")
        print("networks keep all rules;", {a: len(i) for a, i in plan(t).items()})
        return
    s = score(n, t, json.loads(Path(arms).read_text()), Path(rest[0]))
    Path(rest[1]).write_text(json.dumps(s, indent=1, allow_nan=False) + "\n")
    print(json.dumps({k: s[k] for k in ("met", "numbers", "failed")}, indent=1))


if __name__ == "__main__":
    main()
