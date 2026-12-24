"""Own recount of a B5 run from the event logs alone, not using the evaluator's scores or the frozen analysis.

    python recount.py RUN_DIR SEED [SUMMARY.json]

A ticket counts as right when its log ends as the log of REF on the same ticket ends: the same returns, exchanges and
orders with the same reason, and the same way of closing. This is stricter than the evaluator in one known case: a
request that was carried out and then escalated all the same. Such tickets are listed, not hidden. Written and tried on
the trial seeds before any hidden score was seen.
"""

import json
import sys
from fractions import Fraction
from math import comb, sqrt
from pathlib import Path

ARMS = ["NULL", "YES", "REF", "W-O", "W-P", "W-Pg", "W-A", "W-Ag", "W-4", "W-4g", "T-P", "T-4", "T-4R"]
PAIRS = {
    "C1": ("W-Pg", "W-P"),
    "C2": ("W-Ag", "W-Pg"),
    "C3": ("W-4g", "W-Pg"),
    "C4": ("T-4R", "T-4"),
    "C5": ("W-4g", "T-4"),
}


def end(row):
    did, closed = [], None
    for e in map(json.loads, row["events"]):
        p = e["payload"]
        if e["type"] == "return_opened":
            did.append(
                ("return", p["purpose"], p["order"], p["line"], p["qty"], p["new_sku"], p["reason"], p["due_cents"])
            )
        elif e["type"] == "order_placed":
            did.append(
                (
                    "order",
                    p["origin"],
                    p["origin_ref"],
                    tuple((x["sku"], x["qty"], x["unit_price_cents"]) for x in p["lines"]),
                )
            )
        elif e["type"] == "ticket_closed":
            closed = "refused" if p["resolution"] == "no_action" else p["resolution"]  # one outcome under SPEC.md
        elif e["type"] == "ticket_escalated":
            closed = "escalated"
    return sorted(did, key=repr), closed


def load(path):
    with open(path) as f:
        next(f)
        return {r["card"]["episode"]: r for r in map(json.loads, f)}


folder, seed = Path(sys.argv[1]), sys.argv[2]
runs = {a: load(folder / f"{a}-{seed}.jsonl") for a in ARMS if (folder / f"{a}-{seed}.jsonl").exists()}
ref = {k: end(r) for k, r in runs["REF"].items()}
right = {a: {k: end(r) == ref[k] for k, r in rows.items()} for a, rows in runs.items()}
out = {
    "right": {a: [sum(v.values()), len(v)] for a, v in right.items()},
    "differs_from_evaluator": {a: [k for k in v if v[k] != runs[a][k]["score"]["correct"]] for a, v in right.items()},
}
found = {}
for c, (x, y) in PAIRS.items():
    keys = [k for k in right[x] if k in right[y]]
    b = sum(right[x][k] and not right[y][k] for k in keys)
    d = sum(right[y][k] and not right[x][k] for k in keys)
    m, n = b + d, len(keys)
    p = float(min(Fraction(1), sum(Fraction(comb(m, i), 2**m) for i in range(m + 1) if comb(m, i) <= comb(m, b))))
    u, w = (b + 1) / (n + 2), (d + 1) / (n + 2)
    h = 1.959964 * sqrt((u + w - (u - w) ** 2) / (n + 2))
    found[c] = {"n": n, "first": b, "second": d, "diff": (b - d) / n, "low": u - w - h, "high": u - w + h, "p": p}
last = 0.0
for i, c in enumerate(sorted(found, key=lambda c: found[c]["p"])):
    last = found[c]["holm"] = max(last, min(1.0, (5 - i) * found[c]["p"]))
out["comparisons"] = found
if len(sys.argv) > 3:
    s = json.loads(Path(sys.argv[3]).read_text())["comparisons"]
    out["same_as_summary"] = {
        c: all(
            abs(g - h) < 1e-4
            for g, h in (
                (v["first"], s[c]["only_first_right"]),
                (v["second"], s[c]["only_second_right"]),
                (v["n"], s[c]["tickets"]),
                (v["diff"], s[c]["difference"]),
                (v["low"], s[c]["interval_95"][0]),
                (v["high"], s[c]["interval_95"][1]),
                (v["p"], s[c]["p"]),
                (v["holm"], s[c]["holm_p"]),
            )
        )
        for c, v in found.items()
    }
print(json.dumps(out, indent=1))
