"""CKP-2: judge the cases (CKP2_REGISTRATION.md, sections 5 and 6).

python ckp2_judge.py gate OUT
python ckp2_judge.py test OUT
"""

from __future__ import annotations

import gzip
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "campaign4" / "ws4")]

from analyze import holm, wilcoxon_exact  # noqa: E402  (as in WS4)
from ckp2 import OUTSIDE  # noqa: E402
from ckp2_world import END, FAMILIES, HELD, R, average  # noqa: E402

PROGRAMS = ("check", "simple-check", "files-only", *OUTSIDE)
mean = statistics.mean


def needed(line: dict) -> int:
    """What the undisturbed run needs after step 1,500."""
    after, target = [x for x in line["undisturbed"] if x[0] > R], average(line["undisturbed"][-5:])
    return next(after[i - 1][0] for i in range(5, len(after) + 1) if average(after[i - 5 : i]) <= target)


def costs(line: dict) -> dict:
    """Lost steps for each snapshot; not recovered or too long = the limit."""
    limit, clean = END - needed(line), line["newest_clean"]
    lost = {int(c): n for c, n in line["lost"].items()}
    out = {}
    for c in HELD:
        n = lost[max(c, clean)]
        out[c] = limit if n is None else min(limit, n + max(0, clean - c))
    return out


def valid(line: dict) -> list[str]:
    """V1 and V5: up to the fault the recorded run equals the undisturbed, unrecorded one; after it nothing does."""
    same = {int(c): d == line["undisturbed_digests"][c] for c, d in line["digests"].items()}
    ok = sorted(same) == list(HELD) and all(same[c] == (c <= line["newest_clean"]) for c in HELD)
    return [] if ok else [f"V1 {line['case']}"]


def unsafe(line: dict, cost: dict, program: str) -> bool:
    c, clean = line["choices"][program]["snapshot"], line["newest_clean"]
    return c > clean and cost[c] - cost[clean] >= 100


def compare(kinds: dict, harmful: list, form: str, rivals: tuple) -> dict:
    out = {}
    for rival in rivals:
        saved = {k: kinds[k][rival] - kinds[k][form] for k in harmful}
        # Averages are floats: without rounding, equal savings would not share their rank.
        p = wilcoxon_exact([round(v, 6) for v in saved.values()])["p"]
        out[rival] = {"average_saved": mean(saved.values()), "saved": saved, "p": p}
    for rival, p in holm({r: t["p"] for r, t in out.items()}).items():
        out[rival] |= {"p_holm": p, "holds": out[rival]["average_saved"] > 0 and p < 0.05}
    return out


def rules(form: str, cases: list, healthy: list, kinds: dict, harmful: list, overall: dict) -> dict:
    """F1 to F3 for one form of our function."""
    left = {f: [x["choices"][form]["snapshot"] == R for x in healthy if x["family"] == f] for f in FAMILIES}
    best = min(OUTSIDE, key=overall.get)
    room = overall[best] - overall["perfect"]
    share = (overall[best] - overall[form]) / room if room > 0 else None
    against = compare(kinds, harmful, form, OUTSIDE)
    better = all(t["holds"] for t in against.values()) and share is not None and share >= 0.5
    bad = defaultdict(list)
    for x in cases:
        u = unsafe(x, costs(x), form)
        for group in ("all", x["family"], x["kind"]):
            bad[group].append(u)
    bad = {k: mean(v) for k, v in bad.items()}
    alone = sum(map(sum, left.values()))
    return {
        "F1": {
            "newest_named": alone,
            "by_family": {f: [sum(v), len(v)] for f, v in left.items()},
            "holds": len(healthy) == 100 and alone >= 95 and all(sum(v) >= 30 for v in left.values()),
        },
        "F2": {
            "best_opponent": best,
            "room": room,
            "share_closed": share,
            "against": against,
            "answer": "nothing to win" if room < 100 else "holds" if better else "fails",
        },
        "F3": {
            "unsafe_share": bad["all"],
            "by_family": {f: bad.get(f) for f in FAMILIES},
            "by_kind": {k: bad[k] for k in kinds},
            "holds": bad["all"] <= 0.1
            and all(bad.get(f, 0) <= 0.15 for f in FAMILIES)
            and all(bad[k] <= 0.5 for k in kinds),
        },
    }


def grouped(cases: list, group) -> dict:
    out: dict = defaultdict(lambda: defaultdict(list))
    for x in cases:
        cost, to = costs(x), out[group(x)]
        to["perfect"].append(min(cost.values()))
        for p in PROGRAMS:
            to[p].append(cost[x["choices"][p]["snapshot"]])
    return {k: {p: mean(v) for p, v in t.items()} for k, t in out.items()}


def judge(cases: list[dict], healthy: list[dict]) -> dict:
    kinds = grouped(cases, lambda x: x["kind"])
    harmful = [k for k, t in kinds.items() if t["newest"] >= 50]
    overall = {p: mean(kinds[k][p] for k in harmful) for p in (*PROGRAMS, "perfect")}
    forms = {f: rules(f, cases, healthy, kinds, harmful, overall) for f in PROGRAMS[:3]}
    named = [x["choices"]["check"]["notes"]["before_break"] == x["newest_clean"] for x in cases]
    estimates = [
        [x["case"], n["damage"]["steps"], costs(x)[R] - costs(x)[x["newest_clean"]] + R - x["newest_clean"]]
        for x in cases
        if (n := x["choices"]["check"]["notes"])["damage"] and n["before_break"] == x["newest_clean"]
    ]
    return {
        "healthy": {p: sum(x["choices"][p]["snapshot"] == R for x in healthy) for p in PROGRAMS},
        "harmless_kinds": [k for k in kinds if k not in harmful],
        "average_lost": overall,
        "rules": forms,
        "F4": compare(kinds, harmful, "check", ("simple-check",))["simple-check"],
        "kinds": kinds,
        "beside": {
            "families": grouped([x for x in cases if x["kind"] in harmful], lambda x: x["family"]),
            "strengths": grouped(cases, lambda x: ("weak", "middle", "strong")[int(x["case"].rsplit("-", 1)[1]) % 3]),
            "plans": grouped(cases, lambda x: x["settings"]["plan"]),
            "break_named_exactly": [sum(named), len(named)],
            "unsafe": {p: sum(unsafe(x, costs(x), p) for x in cases) for p in PROGRAMS},
            "estimates": estimates,  # case, estimated damage, damage as measured from the newest clean snapshot
            "worlds_drawn": sum(x["worlds_drawn"] for x in cases + healthy),
        },
        "wrong": [w for x in cases + healthy for w in valid(x)],
    }


def main() -> None:
    what, out = sys.argv[1], Path(sys.argv[2])
    lines = [json.loads(gzip.decompress(f.read_bytes())) for f in sorted((out / "raw").glob("*.json.gz"))]
    res = judge([x for x in lines if x["kind"] != "healthy"], [x for x in lines if x["kind"] == "healthy"])
    if what == "gate":
        r = res["rules"]["check"]
        res["gate"] = {
            "something_to_win": r["F2"]["room"] >= 100,
            "half_closed": r["F2"]["share_closed"] is not None and r["F2"]["share_closed"] >= 0.5,
            "healthy_left_alone": r["F1"]["newest_named"] >= 95,
        }
        res["passed"] = all(res["gate"].values())
    (out / f"{what}.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
