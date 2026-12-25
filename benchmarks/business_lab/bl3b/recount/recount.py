"""Own recount of BL-3b from the event logs alone, not using the evaluator's scores or the frozen analysis.

    python recount.py RUN_DIR SEED [SUMMARY.json]

Counted as in BL-3: a ticket is right when its log ends as the log of REF on the same ticket ends. This is stricter than
the evaluator in one known case, a request that was carried out and then escalated all the same. Such tickets are
listed, not hidden. Written and tried without a hidden score.
"""

import json
import sys
from fractions import Fraction
from math import comb, sqrt
from pathlib import Path

M, N = "meridian", "maserlund"
EXAMPLES = ["old", "new", "none"]
WANTED = {
    "H1": ((N, "old", "W-Ag"), (M, "old", "W-Ag")),
    "H2": ((N, "new", "W-Ag"), (N, "old", "W-Ag")),
    "H3": ((N, "new", "W-Ag"), (M, "old", "W-Ag")),
    "H4": ((M, "new", "W-Ag"), (M, "old", "W-Ag")),
    "H5": ((N, "none", "W-Ag"), (N, "old", "W-Ag")),
    "H6": ((N, "new", "W-Ag"), (N, "new", "W-Pg")),
}


def end(row):
    did, closed = [], None
    for e in map(json.loads, row["events"]):
        p = e["payload"]
        if e["type"] == "return_opened":
            keys = ("purpose", "order", "line", "qty", "new_sku", "reason", "due_cents")
            did.append(("return", *(p[k] for k in keys)))
        elif e["type"] == "order_placed":
            sold = tuple((x["sku"], x["qty"], x["unit_price_cents"]) for x in p["lines"])
            did.append(("order", p["origin"], p["origin_ref"], sold))
        elif e["type"] == "ticket_closed":
            closed = "refused" if p["resolution"] == "no_action" else p["resolution"]  # one outcome under SPEC.md
        elif e["type"] == "ticket_escalated":
            closed = "escalated"
    return sorted(did, key=repr), closed


def load(path):
    with open(path) as f:
        next(f)
        return {r["card"]["episode"]: r for r in map(json.loads, f)}


def pairs(x, y):
    keys = [k for k in x if k in y]
    b, d = sum(x[k] and not y[k] for k in keys), sum(y[k] and not x[k] for k in keys)
    m, n = b + d, len(keys)
    p = float(min(Fraction(1), sum(Fraction(comb(m, i), 2**m) for i in range(m + 1) if comb(m, i) <= comb(m, b))))
    u, w = (b + 1) / (n + 2), (d + 1) / (n + 2)
    h = 1.959964 * sqrt((u + w - (u - w) ** 2) / (n + 2))
    return {"n": n, "first": b, "second": d, "diff": (b - d) / n, "low": u - w - h, "high": u - w + h, "p": p}


def holm(family):
    last = 0.0
    for i, c in enumerate(sorted(family, key=lambda c: family[c]["p"])):
        last = family[c]["holm"] = max(last, min(1.0, (len(family) - i) * family[c]["p"]))
    return family


def invented(rows):
    """How often the product code read is in none of the catalogue rows that the model was shown."""
    n = 0
    for r in rows.values():
        table, _, _ = r["turns"][0]["new_messages"][-1]["content"].partition("\n\nE-mail: ")
        n += str(r["note"]["read"]["sku"]) not in [x.split(": ")[-1] for x in table.split("\n")[1:]]
    return n


folder, seed = Path(sys.argv[1]), sys.argv[2]
out, right, codes = {"right": {}, "differs_from_evaluator": {}}, {}, {}
for shop in (M, N):
    ref = {k: end(r) for k, r in load(folder / shop / "any" / f"REF-{seed}.jsonl").items()}
    for example in ("any", *EXAMPLES):
        for f in sorted((folder / shop / example).glob(f"*-{seed}.jsonl")):
            if f.name.startswith("answers-"):
                continue
            arm, rows = f.name[: -len(f"-{seed}.jsonl")], load(f)
            name = f"{shop}/{example}/{arm}"
            mine = right[shop, example, arm] = {k: end(r) == ref[k] for k, r in rows.items()}
            out["right"][name] = [sum(mine.values()), len(mine)]
            out["differs_from_evaluator"][name] = [k for k in mine if mine[k] != rows[k]["score"]["correct"]]
            if example != "any":
                codes[name] = invented(rows)
out["code_in_no_row_shown"] = codes
found = out["comparisons"] = holm({h: pairs(right[x], right[y]) for h, (x, y) in WANTED.items()})
if len(sys.argv) > 3:
    s = json.loads(Path(sys.argv[3]).read_text())
    names = {"n": "tickets", "first": "only_first_right", "second": "only_second_right", "diff": "difference"}
    out["same_as_summary"] = {
        h: all(abs(v[k] - s["comparisons"][h][x]) < 1e-4 for k, x in (names | {"p": "p", "holm": "holm_p"}).items())
        and all(abs(v[k] - x) < 1e-4 for k, x in zip(("low", "high"), s["comparisons"][h]["interval_95"], strict=True))
        for h, v in found.items()
    } | {"codes": all(v == s["arms"][name]["product_codes"]["not in the rows"] for name, v in codes.items())}
print(json.dumps(out, indent=1))
