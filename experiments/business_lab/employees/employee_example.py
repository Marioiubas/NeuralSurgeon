"""The analysis fixed in `BL3B_REGISTRATION.md`: H1 to H6, the answer in words, L1 to L10 and the descriptions.

    CODEPROOF_BIN=... python employee_example.py RUN_DIR SEED OUT_DIR

RUN_DIR holds a folder for each of the two shops, with `any/` for the scripts, `W-O` and the `scenarios.jsonl` made
before them, and `old/`, `new/` and `none/` for the readers. What was not run or not measured is `null` with a
status, never zero.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import employee_export
from employee_compare import compare, criteria, described, guard, judge
from employee_run import LIMITATION
from employee_shops import HELD, M, N, Twin, adjusted, misread, nothing_old_moved, twins, words
from employee_study import EXAMPLE_ARMS, READERS, SHOPS, TWINS, as_lines, bizlab, scenarios
from employee_tools import COMPANY, Json
from employee_workflow import EXAMPLES

SCRIPTED = EXAMPLE_ARMS["any"][1:]
READING = EXAMPLE_ARMS["old"]
COMPARISONS = {
    "H1": (f"{N}/old/W-Ag", f"{M}/old/W-Ag"),
    "H2": (f"{N}/new/W-Ag", f"{N}/old/W-Ag"),
    "H3": (f"{N}/new/W-Ag", f"{M}/old/W-Ag"),
    "H4": (f"{M}/new/W-Ag", f"{M}/old/W-Ag"),
    "H5": (f"{N}/none/W-Ag", f"{N}/old/W-Ag"),
    "H6": (f"{N}/new/W-Ag", f"{N}/new/W-Pg"),
}
#: SHA-256 of the first reader's prompt at BL-3's freeze, as JSON.
OLD_PROMPT = "e22c860327a5b5ed09b40a1694fcaf9ee4e75c53297cd05ed6f203e0997632d5"
Rows = dict[str, Json]


def answer(h: Json) -> str:
    """The table in section 4 of the registration."""
    h1, h2, h3 = (h[k]["words"] for k in ("H1", "H2", "H3"))
    if "worse" not in h1:
        return "the fall did not repeat; nothing is said about its cause"
    if "better" in h2:
        if "worse" not in h3:
            return "the example explains the fall" if "held" in h3 else "open"
        return "the example explains most of it; less than 5 points remain" if "held" in h3 else "both play a part"
    if h["H2"]["interval_95"][1] < -HELD and "worse" in h3:
        return "the example does not explain it; what is new in the shop does"
    return "open"


def only_the_example_differs(old: Rows, other: Rows, version: str) -> bool:
    """L9, on what the models were sent. The second prompt is there only after a return or an exchange was read."""

    def same(a: Json, b: Json) -> bool:
        (x, *_), (y, *_) = a["turns"], b["turns"]
        was, now = x["new_messages"], y["new_messages"]
        text = was[0]["content"]
        changed = text.replace(EXAMPLES["old"], EXAMPLES[version])
        rest = zip(a["turns"][1:], b["turns"][1:], strict=False)
        return (
            text.count(EXAMPLES["old"]) == 1
            and now == [was[0] | {"content": changed}, *was[1:]]
            and all(s["new_messages"] == t["new_messages"] for s, t in rest)
        )

    return old.keys() == other.keys() and all(same(old[e], other[e]) for e in old)


def old_is_the_prompt_of_bl3(rows: Rows, shop: str) -> bool:
    """L10."""
    texts = {r["turns"][0]["new_messages"][0]["content"].replace(SHOPS[shop], COMPANY) for r in rows.values()}
    return [hashlib.sha256(json.dumps(t, ensure_ascii=False).encode()).hexdigest() for t in texts] == [OLD_PROMPT]


def codes(rows: Iterable[Json], version: str) -> Json:
    """Whether the product code was copied from the rows shown."""
    example = EXAMPLES[version].removeprefix(", like ") or None
    count: Counter[str] = Counter()
    for r in rows:
        shown = r["turns"][0]["new_messages"][1]["content"].split("\n\nE-mail: ")[0]
        there = {line.rsplit(": ", 1)[1] for line in shown.splitlines()[1:]}
        code = str(r["note"]["read"]["sku"])
        if code in there:
            count["copied"] += 1
            continue
        count["not in the rows"] += 1
        count["starts with LAMP-"] += code.startswith("LAMP-")
        count["four digits, hyphen, two digits"] += re.fullmatch(r"\d{4}-\d\d", code) is not None
        count["the example itself"] += code == example
        count["only one row was shown"] += len(there) == 1
        count["right all the same"] += r["score"]["correct"]
    names = ("copied", "not in the rows", "starts with LAMP-", "four digits, hyphen, two digits")
    out: Json = {k: count[k] for k in (*names, "the example itself", "only one row was shown", "right all the same")}
    return out | ({} if example else {"the example itself": None})


def main() -> None:
    folder, seed, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    heads: dict[str, Json] = {}  # by "shop/example"
    runs: dict[str, dict[str, Rows]] = {}
    judged_by: Json = {}
    begun: dict[str, list[Json]] = {}
    for shop in (M, N):
        begun[shop] = [json.loads(x) for x in (folder / shop / "any" / "scenarios.jsonl").read_text().splitlines()]
        for example in ("any", *EXAMPLES):
            place = f"{shop}/{example}"
            files = {a: folder / place / f"{a}-{seed}.jsonl" for a in (SCRIPTED if example == "any" else READING)}
            heads[place], runs[place] = {}, {}
            for arm, file in files.items():
                if file.exists():
                    heads[place][arm], rows = employee_export.load(file)
                    runs[place][arm] = {r["card"]["episode"]: r for r in rows}
            judged_by[place] = judge(os.environ.get("CODEPROOF_BIN"), files, runs[place], out / "codeproof" / place)

    checks: Json = {}
    for shop in (M, N):
        scripts = f"{shop}/any"
        for example in EXAMPLES:
            place = f"{shop}/{example}"
            j = judged_by[scripts]
            both = j | {"arms": j["arms"] | judged_by[place]["arms"]} if j else {}
            all_runs = runs[scripts] | runs[place]
            checks[place] = criteria(heads[scripts] | heads[place], all_runs, begun[shop], both, (*SCRIPTED, *READING))
    small = any(h["company"].endswith("-small") for place in heads.values() for h in place.values())
    where = {shop: [*(["small"] if small else []), *([] if shop == M else [shop])] for shop in (M, N)}
    products = {shop: bizlab("products", seed, where[shop]) for shop in (M, N)}
    ruling = {shop: {r["episode"]: r for r in bizlab("rulings", seed, where[shop])} for shop in (M, N)}
    same = {shop: scenarios(seed, where[shop]) == begun[shop] for shop in (M, N)}
    twin = twins(Twin(products[M], products[N]), runs[f"{M}/any"], runs[f"{N}/any"], begun)
    old = nothing_old_moved(heads)
    named = {
        "examples": all(h.get("example") == p.split("/")[1] for p, place in heads.items() for h in place.values()),
        "differences": {
            f"{shop}/{v}/{arm}": only_the_example_differs(runs[f"{shop}/old"][arm], runs[f"{shop}/{v}"][arm], v)
            for shop in (M, N)
            for v in ("new", "none")
            for arm in READING
            if arm in runs[f"{shop}/old"] and arm in runs[f"{shop}/{v}"]
        },
    }

    def everywhere(*names: str) -> bool | None:
        found = [c[k] for c in checks.values() for k in names]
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
        "L9": named["examples"]
        and len(named["differences"]) == 2 * 2 * len(READING)
        and all(named["differences"].values()),
        "L10": all(
            arm in runs[f"{shop}/old"] and old_is_the_prompt_of_bl3(runs[f"{shop}/old"][arm], shop)
            for shop in (M, N)
            for arm in READING
        ),
    }
    flat = {f"{place}/{arm}": rows for place, arms in runs.items() for arm, rows in arms.items()}
    family = adjusted({h: {"arms": list(pair)} | compare(*pair, flat) for h, pair in COMPARISONS.items()})
    ready = all("holm_p" in c for c in family.values())
    for c in family.values():
        c["words"] = words(c) if ready else None

    arms: Json = {}
    for place, mine in runs.items():
        shop, example = place.split("/")
        for arm in SCRIPTED if example == "any" else READING:
            if arm not in mine:
                arms[f"{place}/{arm}"] = {"status": "not run"}
                continue
            nowhere = folder / place / "not-measured"
            one = described(arm, heads[place][arm], mine[arm], runs[f"{shop}/any"].get("REF"), nowhere)
            one["codeproof"] = judged_by[place].get("arms", {}).get(arm)
            if arm in READERS:
                one["misread"] = misread(mine[arm].values(), ruling[shop])
            if arm in READING:
                one["product_codes"] = codes(mine[arm].values(), example)
            arms[f"{place}/{arm}"] = one
    summary = {
        "schema": "neuralsurgeon.bizlab-bl3b-summary/v1",
        "seed": seed,
        "customer": "scripted",
        "examples": {k: v.removeprefix(", like ") or None for k, v in EXAMPLES.items()},
        "scenarios_sha256": {
            shop: hashlib.sha256((folder / shop / "any" / "scenarios.jsonl").read_bytes()).hexdigest()
            for shop in (M, N)
        },
        "criteria": valid,
        "criteria_by_place": checks,
        "twins": twin,
        "nothing_old_moved": old,
        "only_the_example_differs": named,
        "valid": all(valid.values()),
        "comparisons": family,
        "answer": answer(family) if ready else None,
        "guard": {
            place: {p: guard(mine[p], mine[g]) for g, p in TWINS.items() if {g, p} <= mine.keys()}
            for place, mine in runs.items()
            if not place.endswith("/any")
        },
        "arms": arms,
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
