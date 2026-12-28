"""CKP-1: judge the cases (CKP1_REGISTRATION.md, sections 5 and 6).

python ckp1_judge.py gate OUT
python ckp1_judge.py test OUT
"""

from __future__ import annotations

import gzip
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "campaign4" / "ws4")]

from analyze import holm, wilcoxon_exact  # noqa: E402  (as in WS4)
from ckp1 import RIVALS  # noqa: E402
from ckp1_world import END, HELD, R, average  # noqa: E402

PROGRAMS = ("check", *RIVALS, "jump-4")
mean = statistics.mean


def needed(line: dict) -> int:
    """What the undisturbed run needs after step 1,500."""
    after, target = [x for x in line["undisturbed"] if x[0] > R], average(line["undisturbed"][-5:])
    return next(after[i - 1][0] for i in range(5, len(after) + 1) if average(after[i - 5 : i]) <= target)


def costs(line: dict) -> dict:
    """Lost steps for each held checkpoint; not recovered or too long = the limit."""
    limit, clean = END - needed(line), line["newest_clean"]
    lost = {int(c): n for c, n in line["lost"].items()}
    out = {}
    for c in HELD:
        n = lost[max(c, clean)]
        out[c] = limit if n is None else min(limit, n + max(0, clean - c))
    return out


def valid(line: dict) -> list[str]:
    """V1: before the fault everything equals the undisturbed run, after it nothing does."""
    same = {int(c): d == line["undisturbed_digests"][c] for c, d in line["digests"].items()}
    ok = sorted(same) == list(HELD) and all(same[c] == (c <= line["newest_clean"]) for c in HELD)
    return [] if ok else [f"V1 {line['case']}"]


def judge(cases: list[dict], healthy: list[dict]) -> dict:
    kinds: dict = defaultdict(lambda: defaultdict(list))
    for line in cases:
        cost, clean = costs(line), line["newest_clean"]
        to = kinds[line["kind"]]
        to["perfect"].append(min(cost.values()))
        for p in PROGRAMS:
            c = line["choices"][p]["checkpoint"]
            to[p].append(cost[c])
            to[p + " unsafe"].append(c > clean and cost[c] - cost[clean] >= 100)
            to[p + " too far"].append(c < clean or (c == clean and cost[clean] - cost[R] >= 100))
        to["found"].append(bool(line["choices"]["check"]["notes"]))
    average_lost = {k: {w: mean(t[w]) for w in (*PROGRAMS, "perfect")} for k, t in kinds.items()}
    harmful = [k for k, t in average_lost.items() if t["newest"] >= 50]
    overall = {w: mean(average_lost[k][w] for k in harmful) for w in (*PROGRAMS, "perfect")}
    best = min(RIVALS, key=overall.get)
    room = overall[best] - overall["perfect"]
    share = (overall[best] - overall["check"]) / room if room > 0 else None
    against = {}
    for rival in RIVALS:
        saved = {k: average_lost[k][rival] - average_lost[k]["check"] for k in harmful}
        against[rival] = {
            "average_saved": mean(saved.values()),
            "saved": saved,
            "p": wilcoxon_exact(list(saved.values()))["p"],
        }
    for rival, p in holm({r: t["p"] for r, t in against.items()}).items():
        against[rival] |= {"p_holm": p, "holds": against[rival]["average_saved"] > 0 and p < 0.05}
    k2 = all(t["holds"] for t in against.values()) and share is not None and share >= 0.5
    unsafe = {k: mean(t["check unsafe"]) for k, t in kinds.items()}
    everywhere = [u for t in kinds.values() for u in t["check unsafe"]]
    left = {p: sum(x["choices"][p]["checkpoint"] == R for x in healthy) for p in PROGRAMS}
    return {
        "healthy": {"cases": len(healthy), "newest_named": left},
        "K1": len(healthy) == 100 and left["check"] >= 95,
        "K2": {
            "harmless_kinds": [k for k in kinds if k not in harmful],
            "average_lost": overall,
            "best_rival": best,
            "room": room,
            "share_closed": share,
            "against": against,
            "answer": "nothing to win" if room < 100 else "holds" if k2 else "fails",
        },
        "K3": {
            "unsafe_share": mean(everywhere),
            "by_kind": unsafe,
            "holds": mean(everywhere) <= 0.1 and max(unsafe.values()) <= 0.5,
        },
        "kinds": average_lost,
        "beside": {
            "found": {k: mean(t["found"]) for k, t in kinds.items()},
            "unsafe": {p: sum(sum(t[p + " unsafe"]) for t in kinds.values()) for p in PROGRAMS},
            "too_far": {p: sum(sum(t[p + " too far"]) for t in kinds.values()) for p in PROGRAMS},
            "by_strength": by_strength(cases),
            "plans_of_healthy_worlds": dict(Counter(x["settings"]["plan"] for x in healthy)),
            "worlds_drawn": sum(x["worlds_drawn"] for x in cases + healthy),
            "V5_median_change": statistics.median(abs(n) for x in healthy if (n := x["lost"][str(R)]) is not None)
            if healthy
            else None,
        },
        "wrong": [w for x in cases + healthy for w in valid(x)],
    }


def by_strength(cases: list[dict]) -> dict:
    out: dict = defaultdict(lambda: defaultdict(list))
    for line in cases:
        cost = costs(line)
        level = ("weak", "middle", "strong")[int(line["case"].rsplit("-", 1)[1]) % 3]
        out[level]["perfect"].append(min(cost.values()))
        for p in PROGRAMS:
            out[level][p].append(cost[line["choices"][p]["checkpoint"]])
    return {level: {p: mean(v) for p, v in t.items()} for level, t in out.items()}


def main() -> None:
    what, out = sys.argv[1], Path(sys.argv[2])
    lines = [json.loads(gzip.decompress(f.read_bytes())) for f in sorted((out / "raw").glob("*.json.gz"))]
    res = judge([x for x in lines if x["kind"] != "healthy"], [x for x in lines if x["kind"] == "healthy"])
    if what == "gate":
        k = res["K2"]
        res["gate"] = {
            "something_to_win": k["room"] >= 100,
            "half_closed": k["share_closed"] is not None and k["share_closed"] >= 0.5,
            "healthy_left_alone": res["K1"],
        }
        res["passed"] = all(res["gate"].values())
    (out / f"{what}.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
