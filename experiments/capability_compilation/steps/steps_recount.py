"""Counts the criteria a second time. Shares no code with `steps_score.py`; compares with OUT/result.json.

python steps_recount.py OUT"""

import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
old = Path(__file__).resolve().parents[3] / "benchmarks/capability_compilation/pilot"


def read(p):
    return json.loads(p.read_text()) if p.is_file() else None


def plain(a):
    """An answer as one text; reasons and other extras do not count."""
    if a is None:
        return "nothing"
    if a["do"] in ("not_allowed", "not_decided"):
        return a["do"]
    return a["do"] + "|" + "|".join(f"{k}={a['args'][k]!r}" for k in sorted(a["args"]))


complete, framed, hits, clean, seen = [], 0, {}, {}, {}
for shop in ("tools", "pool", "bikes", "gardens"):
    wanted = {k: plain(v["right"]) for k, v in read(old / shop / "right.json").items() if k.startswith("m")}
    assert len(wanted) == 40 and "nothing" not in wanted.values()
    frame = read(out / shop / "frame.json")
    ok = bool(frame) and frame["frame"] is not None and frame["code"] is not None
    framed += ok
    for arm in ("compiled", "compiled-without-model"):
        made = read(out / shop / f"{arm}.json")
        ok = ok and bool(made) and len(made["parts"]) > 0 and None not in [p["code"] for p in made["parts"]]
    if ok:
        complete.append(shop)
    for arm in ("compiled", "compiled-without-model", "strong-reader", "reference", "direct", "free"):
        rows = read(out / shop / f"answers-{arm}.json")
        if rows is not None:
            hits[arm, shop] = sum(plain(r["answer"]) == wanted[k] for k, r in rows.items())
            clean[arm, shop] = sum(r["errors"] == [] for r in rows.values())
            seen[arm, shop] = len(rows)


def ratio(table, arm, shops):
    n = sum(seen.get((arm, s), 0) for s in shops)
    return (sum(table.get((arm, s), 0) for s in shops), n) if n else None


def least(r, percent):
    return None if r is None else 100 * r[0] >= percent * r[1]


every = ("tools", "pool", "bikes", "gardens")
enough = len(complete) >= 3
a, b = (ratio(hits, x, complete) if enough else None for x in ("compiled", "compiled-without-model"))
strong, direct = (ratio(hits, x, every) for x in ("strong-reader", "direct"))
strong = strong if framed == 4 and strong and strong[1] == 160 else None
direct = direct if direct and direct[1] == 160 else None
states = [
    t["status"] for p in out.glob("*/calls/*") if not p.name.startswith(("strong", "direct")) for t in read(p)["tries"]
]
passed = {
    "S1": enough,
    "S2": least(strong, 90),
    "S3": 10 * states.count("cut") <= len(states) if states else None,
    "P2": 4 * b[0] <= 3 * b[1] and 10 * (a[0] - b[0]) >= a[1] if a and b and a[1] == b[1] else None,
    "P3": least(direct, 90),
    "P4": least(ratio(clean, "compiled", complete) if enough else None, 95),
}
first = read(out / "result.json")
print(json.dumps({"passed": passed, "right": {f"{x} {s}": [n, seen[x, s]] for (x, s), n in hits.items()}}, indent=1))
differ = [k for k in passed if passed[k] != first["passed"][k]]
for (arm, shop), n in hits.items():
    row = first["by_business"][arm][shop]
    if (row["right"], row["no_error"], row["asked"]) != (n, clean[arm, shop], seen[arm, shop]):
        differ.append(f"{arm} {shop}")
if [states.count("cut"), len(states)] != first["cut_calls_of_the_compiler"] or complete != first["complete"]:
    differ.append("calls or complete businesses")
print("the two counts agree" if not differ else f"THEY DIFFER: {differ}")
sys.exit(bool(differ))
