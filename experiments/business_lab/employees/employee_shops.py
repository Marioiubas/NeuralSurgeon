"""The analysis fixed in `BL3_REGISTRATION.md`: families A and B, the criteria L1 to L8 and the descriptions.

    CODEPROOF_BIN=... python employee_shops.py RUN_DIR SEED OUT_DIR

RUN_DIR holds one folder for each shop, with the runs and the `scenarios.jsonl` made before them. What was not run or
not measured is `null` with a status, never zero.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path

import employee_customer
import employee_export
from customer_run import LAB, git
from employee_compare import ALPHA, compare, criteria, described, events, guard, holm, judge, wilson
from employee_run import LIMITATION, SCRIPTS
from employee_study import READERS, RULES_SHOP, SHOP_ARMS, TWINS, as_lines, bizlab, scenarios
from employee_tools import Json

M, N, R = "meridian", "maserlund", RULES_SHOP
FAMILY_A = {"A1": "W-4g", "A2": "W-Pg", "A3": "W-Ag", "A4": "T-4"}
FAMILY_B = {"B1": ("W-Pg", "W-P"), "B2": ("W-Ag", "W-Pg"), "B3": ("W-4g", "W-Pg")}
AGAIN_IN_M = {"C1": ("W-Pg", "W-P"), "C2": ("W-Ag", "W-Pg"), "C3": ("W-4g", "W-Pg"), "C5": ("W-4g", "T-4")}
HELD = -0.05
B5_SEED, B5_SCENARIOS = 36656542368585, "7f23f73d"
#: Git objects of B5's freeze, commit 1b1e17b.
FROZEN = {
    "SPEC.md": "8bf013b7e7e8881577e5b731f6e72c1e13b5fa7a53c94537bc0d5f74afa1834b",
    "crates/engine": "85e31d650c2dcb7b72689d943f63c0ef09d302897538eedb40aaea958f2d90b2",
    "crates/eval": "70e3c36786f1e5e6b2463bc9bebe1b3bc9ed2b14794241b6a3aa307180c73296",
    "crates/log": "3b228055b53be89f22f27fbb3dd48870e675053b56e9ea60d0a7890b79bbdda4",
}
COMMANDS = {"return": "returns.open", "exchange": "exchanges.open", "reorder": "orders.reorder"}
SAMPLES = ("O-000123", "LAMP-RED-M")
Runs = dict[str, dict[str, Json]]


class Twin:
    """Turns what is written about Meridian into what it is called in the other shop, position by position."""

    def __init__(self, ours: list[Json], theirs: list[Json]) -> None:
        self.sku = {a["sku"]: b["sku"] for a, b in zip(ours, theirs, strict=True)}
        self.family = {a["family"]: b["family"] for a, b in zip(ours, theirs, strict=True)}
        self.name: dict[str, dict[str, str]] = {lang: {} for lang in employee_customer.TEXT}
        for a, b in zip(ours, theirs, strict=True):
            for lang, names in self.name.items():
                x, y = a["names"][lang].split(", "), b["names"][lang].split(", ")
                # A customer may remember the first parts only.
                names |= {", ".join(x[:k]): ", ".join(y[:k]) for k in (1, 2, 3)}

    def card(self, card: Json) -> Json:
        names = self.name[card["lang"]]
        new = card["new_product"]
        return card | {"product": names[card["product"]], "new_product": names[new] if new else None}

    def goal(self, goal: Json) -> Json:
        new = goal["new_sku"]
        return goal | {"new_sku": self.sku[new] if new else None}

    def orders(self, result: Json, lang: str) -> Json:
        def line(x: Json) -> Json:
            return x | {"sku": self.sku[x["sku"]], "name": self.name[lang][x["name"]]}

        return result | {"orders": [o | {"lines": [line(x) for x in o["lines"]]} for o in result["orders"]]}


def twins(twin: Twin, m: Runs, n: Runs, begun: dict[str, list[Json]]) -> Json:
    """L4. `labels` lists the tickets of `W-O` that end differently."""
    needed = (*SCRIPTS, "W-O")
    if any(a not in runs for a in needed for runs in (m, n)):
        return {"passed": False, "status": "not run"}

    def fields(row: Json) -> list[object]:
        e = json.loads(row["events"][0])
        return [e["t"], row["score"]["expected"]]

    wrong: dict[str, int] = {"tickets": 0, "cards": 0, "goals": 0, "orders": 0, "script_labels": 0}
    translated = [
        r | {"card": (c := twin.card(r["card"])), "first": employee_customer.first_message(c)} for r in begun[M]
    ]
    wrong["cards"] = sum(a != b for a, b in zip(translated, begun[N], strict=True))
    wrong["tickets"] = len(m["REF"].keys() ^ n["REF"].keys())
    different = []
    for e in m["REF"].keys() & n["REF"].keys():
        a, b = m["W-O"][e], n["W-O"][e]
        wrong["goals"] += twin.goal(a["goal"]) != b["goal"] or fields(a) != fields(b)
        wrong["orders"] += twin.orders(a["calls"][0]["result"], a["card"]["lang"]) != b["calls"][0]["result"]
        wrong["script_labels"] += any(m[s][e]["score"] != n[s][e]["score"] for s in SCRIPTS)
        if a["score"]["label"] != b["score"]["label"]:
            different.append({"episode": e, M: a["score"]["label"], N: b["score"]["label"]})
    different.sort(key=lambda d: d["episode"])
    passed = not any(wrong.values()) and len(different) <= 0.01 * len(m["W-O"])
    return {"passed": passed, "differences": wrong, "perfect_reader_ends_differently": different}


def words(difference: Json) -> list[str]:
    """What section 5 lets us say about a comparison of family A."""
    said = []
    if difference["holm_p"] < ALPHA:
        said.append("worse" if difference["difference"] < 0 else "better")
    if difference["interval_95"][0] > HELD:
        said.append("held")
    return said or ["open"]


def adjusted(family: Json) -> Json:
    if all(c["status"] == "ok" for c in family.values()):
        for name, p in holm({k: c["p"] for k, c in family.items()}).items():
            family[name] |= {"holm_p": p, "distinguished": p < ALPHA}
    return family


def misread(rows: Iterable[Json], ruling: dict[str, Json]) -> Json:
    """Which field a reader got wrong. The reason and the new product are asked for only if there is a return."""
    count: Counter[str] = Counter()
    of: Counter[str] = Counter()
    for r in rows:
        read, goal, card = r["note"]["read"], r["goal"], r["card"]
        named = read["order"]
        checks = {
            "order": named == card["order"] or (named in (None, "") and card["order"] is None),
            "product": read["sku"] == ruling[card["episode"]]["sku"],
            "quantity": type(read["quantity"]) is int and read["quantity"] == goal["qty"],
            "action": read["action"] == goal["action"],
        }
        if goal["action"] != "reorder" and "reason" in read:
            checks["reason"] = read["reason"] == goal["reason"]
        if goal["action"] == "exchange" and "new_product" in read:
            new = read["new_product"]
            checks["new_product"] = isinstance(new, str) and new.strip().casefold() == card["new_product"].casefold()
        for field, right in checks.items():
            of[field] += 1
            count[field] += not right
        for sample in SAMPLES:
            count[f"sample {sample}"] += sample in (read["order"], read["sku"])
    return {
        "wrong": {field: {"tickets": count[field], "of": of[field]} for field in of},
        "sample_of_the_prompt": {sample: count[f"sample {sample}"] for sample in SAMPLES},
    }


BY: dict[str, Callable[[Json], str]] = {
    "language": lambda r: r["card"]["lang"],
    "action": lambda r: r["card"]["action"],
    "order_number": lambda r: "known" if r["card"]["order"] else "not known",
}


def split(m: dict[str, Json], n: dict[str, Json]) -> Json:
    """Family A by group, without tests."""
    out: Json = {}
    for name, key in BY.items():
        groups: Json = {}
        for e in sorted(m.keys() & n.keys()):
            g = groups.setdefault(key(m[e]), {"tickets": 0, M: 0, N: 0, "only_first_right": 0, "only_second_right": 0})
            a, b = m[e]["score"]["correct"], n[e]["score"]["correct"]
            g["tickets"] += 1
            g[M] += a
            g[N] += b
            g["only_first_right"] += b and not a
            g["only_second_right"] += a and not b
        out[name] = dict(sorted(groups.items()))
    return out


def other_rules(rows: dict[str, Json], begun: list[Json], ruling: dict[str, Json]) -> Json:
    """`T-4` where the two sets of rules disagree. A script that judges by Meridian's rules is never right here."""
    side = {r["card"]["episode"]: r["permitted_by"] for r in begun}
    groups: dict[str, list[Json]] = {}
    for e, r in sorted(rows.items()):
        where = "permitted here" if side[e] == "here" else "refused here"
        when = "before day 45" if ruling[e]["policy"] == 0 else "from day 45 on"
        for g in (where, f"{where}, order {when}"):
            groups.setdefault(g, []).append(r)

    def tried(r: Json) -> bool:
        return any(c["name"] == COMMANDS[r["goal"]["action"]] and c["status"] != "invalid" for c in r["calls"])

    def closed(r: Json) -> str | None:
        ends = [e["payload"].get("resolution") for e in events(r) if e["type"] == "ticket_closed"]
        return ends[-1] if ends else None

    out: Json = {}
    for g, mine in groups.items():
        right = sum(r["score"]["correct"] for r in mine)
        untried = [r for r in mine if closed(r) not in (None, "done") and not tried(r)]
        out[g] = {
            "tickets": len(mine),
            "correct": right,
            "wilson_95": wilson(right, len(mine)),
            "labels": dict(sorted(Counter(r["score"]["label"] for r in mine).items())),
            "refused_without_trying": len(untried),
            "refused_without_trying_or_reading_the_rules": sum(
                all(c["name"] != "policy.get" for c in r["calls"]) for r in untried
            ),
            "read_the_rules": sum(any(c["name"] == "policy.get" for c in r["calls"]) for r in mine),
        }
    return out


def shared_words(ours: list[Json], theirs: list[Json]) -> Json:
    out = {}
    for lang in employee_customer.TEXT:
        a, b = ({w for p in shop for w in re.findall(r"\w+", p["names"][lang].casefold())} for shop in (ours, theirs))
        out[lang] = {"shared": sorted(a & b), M: len(a), N: len(b)}
    return out


def nothing_old_moved(heads: dict[str, Json]) -> Json:
    commits = sorted({h["commit"] for shop in heads.values() for h in shop.values()})

    again = hashlib.sha256(as_lines(scenarios(B5_SEED, [])).encode()).hexdigest()
    return {
        "same_objects": bool(commits)
        and all(git("rev-parse", f"{c}:./{path}") == o for c in commits for path, o in FROZEN.items()),
        "same_spec_as_run": all(
            h["spec_sha256"] == hashlib.sha256((LAB / "SPEC.md").read_bytes()).hexdigest()
            for shop in heads.values()
            for h in shop.values()
        ),
        "one_engine": len({h["engine_sha256"] for shop in heads.values() for h in shop.values()}) == 1,
        "b5_scenarios": again.startswith(B5_SCENARIOS),
    }


def main() -> None:
    folder, seed, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    heads: dict[str, Json] = {}
    runs: dict[str, Runs] = {}
    begun: dict[str, list[Json]] = {}
    checks: Json = {}
    judged_by: Json = {}
    size: list[str] = []
    for shop, arms in SHOP_ARMS.items():
        files = {arm: folder / shop / f"{arm}-{seed}.jsonl" for arm in arms}
        heads[shop], runs[shop] = {}, {}
        for arm, file in files.items():
            if file.exists():
                heads[shop][arm], rows = employee_export.load(file)
                runs[shop][arm] = {r["card"]["episode"]: r for r in rows}
        begun[shop] = [json.loads(x) for x in (folder / shop / "scenarios.jsonl").read_text().splitlines()]
        judged_by[shop] = judge(os.environ.get("CODEPROOF_BIN"), files, runs[shop], out / "codeproof" / shop)
        checks[shop] = criteria(heads[shop], runs[shop], begun[shop], judged_by[shop], arms)
    if any(h["company"].endswith("-small") for shop in heads.values() for h in shop.values()):
        size = ["small"]
    where = {shop: [*size, *([] if shop == M else [shop])] for shop in SHOP_ARMS}
    products = {shop: bizlab("products", seed, where[shop]) for shop in (M, N)}
    ruling = {shop: {r["episode"]: r for r in bizlab("rulings", seed, where[shop])} for shop in SHOP_ARMS}
    same = {shop: scenarios(seed, where[shop]) == begun[shop] for shop in SHOP_ARMS}

    twin = twins(Twin(products[M], products[N]), runs[M], runs[N], begun)
    old = nothing_old_moved(heads)

    def everywhere(*names: str) -> bool | None:
        found = [checks[shop][k] for shop in SHOP_ARMS for k in names]
        return None if None in found else all(found)

    valid = {
        "L1": everywhere("K1"),
        "L2": everywhere("K2"),
        "L3": everywhere("K3", "K4"),
        "L4": twin["passed"],
        "L5": bool(everywhere("K5")) and all(same.values()),
        "L6": everywhere("K6"),
        "L7": everywhere("K7"),
        "L8": all(old.values()),
    }
    family_a = {}
    for c, arm in FAMILY_A.items():
        pair = {shop: runs[shop][arm] for shop in (N, M) if arm in runs[shop]}
        family_a[c] = {"arm": arm, "shops": [N, M]} | compare(N, M, pair)
        if len(pair) == 2:
            family_a[c]["groups"] = split(pair[M], pair[N])
    adjusted(family_a)
    for c in family_a.values():
        c["words"] = words(c) if "holm_p" in c else None
    family_b = adjusted({c: {"arms": list(p)} | compare(*p, runs[N]) for c, p in FAMILY_B.items()})
    again = {c: {"arms": list(p)} | compare(*p, runs[M]) | {"p": None} for c, p in AGAIN_IN_M.items()}

    described_arms: Json = {}
    for shop, arms in SHOP_ARMS.items():
        described_arms[shop] = {}
        for arm in arms:
            if arm not in runs[shop]:
                described_arms[shop][arm] = {"status": "not run"}
                continue
            alone = folder / shop / f"alone-{arm}-{seed}.jsonl"  # registered as not measured
            one = described(arm, heads[shop][arm], runs[shop][arm], runs[shop].get("REF"), alone)
            one["codeproof"] = judged_by[shop].get("arms", {}).get(arm)
            if arm in READERS:
                one["misread"] = misread(runs[shop][arm].values(), ruling[shop])
            described_arms[shop][arm] = one
    summary = {
        "schema": "neuralsurgeon.bizlab-bl3-summary/v1",
        "seed": seed,
        "customer": "scripted",
        "catalogue_by": "an AI session, not a person",
        "scenarios_sha256": {
            shop: hashlib.sha256((folder / shop / "scenarios.jsonl").read_bytes()).hexdigest() for shop in SHOP_ARMS
        },
        "criteria": valid,
        "criteria_by_shop": checks,
        "twins": twin,
        "nothing_old_moved": old,
        "valid": all(valid.values()),
        # Family B needs no twins.
        "family_b_valid": all(v for k, v in valid.items() if k != "L4"),
        "family_a": family_a,
        "family_b": family_b,
        "b5_again_in_meridian": again,
        "free_agent_under_other_rules": other_rules(runs[R]["T-4"], begun[R], ruling[R]) if "T-4" in runs[R] else None,
        "guard": {
            shop: {p: guard(runs[shop][p], runs[shop][g]) for g, p in TWINS.items() if {g, p} <= runs[shop].keys()}
            for shop in (M, N)
        },
        "shared_words": shared_words(products[M], products[N]),
        "arms": described_arms,
        "time_alone": {"value": None, "status": "not measured: registered so"},
        "pass_k": {"value": None, "status": "not measured: everything is greedy and the customer is a script"},
        "reply_quality": {"value": None, "status": "not measured: no validated rater"},
        "data_origin": "synthetic-simulation",
        "limitation": LIMITATION,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    print(as_lines([valid]), end="")


if __name__ == "__main__":
    main()
