"""Own recount of BL-3 from the event logs alone, not using the evaluator's scores or the frozen analysis.

    python recount.py RUN_DIR SEED [SUMMARY.json]

A ticket counts as right when its log ends as the log of REF on the same ticket ends: the same returns, exchanges and
orders with the same reason, and the same way of closing. This is stricter than the evaluator in one known case: a
request that was carried out and then escalated all the same. Such tickets are listed, not hidden. Written and tried on
the trial seed before any hidden score was seen.
"""

import json
import sys
from fractions import Fraction
from math import comb, sqrt
from pathlib import Path

SHOPS = ["meridian", "maserlund", "maserlund-rules"]
M, N, R = SHOPS
ACROSS = {"A1": "W-4g", "A2": "W-Pg", "A3": "W-Ag", "A4": "T-4"}
WITHIN = {"B1": ("W-Pg", "W-P"), "B2": ("W-Ag", "W-Pg"), "B3": ("W-4g", "W-Pg")}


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


folder, seed = Path(sys.argv[1]), sys.argv[2]
out, right = {"right": {}, "differs_from_evaluator": {}}, {}
for shop in SHOPS:
    runs = {
        f.name[: -len(f"-{seed}.jsonl")]: load(f)
        for f in sorted((folder / shop).glob(f"*-{seed}.jsonl"))
        if not f.name.startswith("answers-")
    }
    ref = {k: end(r) for k, r in runs["REF"].items()}
    right[shop] = {a: {k: end(r) == ref[k] for k, r in rows.items()} for a, rows in runs.items()}
    out["right"][shop] = {a: [sum(v.values()), len(v)] for a, v in right[shop].items()}
    out["differs_from_evaluator"][shop] = {
        a: [k for k in v if v[k] != runs[a][k]["score"]["correct"]] for a, v in right[shop].items()
    }
side = {}
for line in (folder / R / "scenarios.jsonl").read_text().splitlines():
    r = json.loads(line)
    side[r["card"]["episode"]] = r["permitted_by"]
out["free_agent_under_other_rules"] = {
    s: [sum(v for k, v in right[R]["T-4"].items() if side[k] == s), sum(side[k] == s for k in right[R]["T-4"])]
    for s in ("here", "meridian")
}
a = {c: pairs(right[N][x], right[M][x]) for c, x in ACROSS.items() if x in right[M]}
found = {"family_a": holm(a), "family_b": holm({c: pairs(right[N][x], right[N][y]) for c, (x, y) in WITHIN.items()})}
out |= found
if len(sys.argv) > 3:
    s = json.loads(Path(sys.argv[3]).read_text())
    names = {"n": "tickets", "first": "only_first_right", "second": "only_second_right", "diff": "difference"}
    out["same_as_summary"] = {
        c: all(abs(v[k] - s[f][c][name]) < 1e-4 for k, name in (names | {"p": "p", "holm": "holm_p"}).items())
        and all(abs(v[k] - x) < 1e-4 for k, x in zip(("low", "high"), s[f][c]["interval_95"], strict=True))
        for f, family in found.items()
        for c, v in family.items()
    }
print(json.dumps(out, indent=1))
