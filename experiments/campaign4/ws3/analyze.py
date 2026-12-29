"""Campaign IV WS3 analysis (protocol amendments A4 and A4.1).

    python analyze.py RAW_DIR OUT_JSON

Confirmatory: E1 L-R vs S-LR-s0, E2 S-LR-q-s0 vs S-LR-s0, E3 L-R-q vs L-R; exact two-sided
McNemar on the 180 paired items, Holm at 0.05. Decision rule as fixed in A4. The A4.1
exploratory arms (-qc) are reported separately and are never recommended.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "personalization" / "campaign3"))

from evaluation import mcnemar, wilson  # noqa: E402


def holm(ps: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm step-down, as in WS2's analyze.py."""
    valid = sorted((p, k) for k, p in ps.items())
    m, out, stop = len(valid), {}, False
    for i, (p, k) in enumerate(valid):
        adj = min(1.0, max(p * (m - i), max([o["p_holm"] for o in out.values()], default=0.0)))
        stop = stop or p > alpha / (m - i)
        out[k] = {"p": p, "p_holm": adj, "significant": not stop}
    return out


REGISTERED = ("det", "S-R", "S-LR-s0", "S-LR-s1", "S-LR-s2", "S-LR-q-s0", "S-LR-q-s1", "S-LR-q-s2", "L-R", "L-R-q")
EXPLORATORY = ("S-LR-qc-s0", "L-R-qc")
ELIGIBLE = ("det", "S-R", "S-LR-s0", "S-LR-q-s0", "L-R", "L-R-q")  # adapters judged on seed 0
FLOOR, SENSITIVITY, TIE = 0.80, (0.70, 0.90), 0.15
SPLITS = ("test_seen", "test_unseen_sku", "test_unseen_biz")


def ok(arm: dict) -> list[bool]:
    return [i["correct"] for i in sorted(arm["items"], key=lambda i: i["id"])]


def recommend(arms: dict, acc: dict, floor: float) -> dict:
    best = max(ELIGIBLE, key=lambda a: acc[a])
    acceptable = []
    for a in ELIGIBLE:
        p = 1.0 if a == best else mcnemar(ok(arms[a]), ok(arms[best]))["p"]
        worse = a != best and acc[a] < acc[best] and p < 0.05
        if acc[a] >= floor and not worse:
            acceptable.append(a)
    if not acceptable:
        return {"floor": floor, "most_accurate": best, "acceptable": [], "recommended": None}
    fastest = min(arms[a]["cost"]["per_query_s"] for a in acceptable)
    tied = [a for a in acceptable if arms[a]["cost"]["per_query_s"] <= fastest * (1 + TIE)]
    rec = min(tied, key=lambda a: arms[a]["cost"]["rss_after_setup_mb"])
    return {"floor": floor, "most_accurate": best, "acceptable": acceptable, "speed_tied": tied, "recommended": rec}


def main() -> None:
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    arms = {p.stem: json.loads(p.read_text()) for p in raw.glob("*.json")}
    missing = [a for a in REGISTERED if a not in arms]
    if missing:
        raise SystemExit(f"missing registered arms: {missing}")
    acc, res = {}, {"arms": {}, "confirmatory": {}, "secondary": {}, "exploratory": {}}
    for name in (*REGISTERED, *(a for a in EXPLORATORY if a in arms)):
        a = arms[name]
        k, n = sum(ok(a)), len(a["items"])
        acc[name] = k / n
        res["arms"][name] = {
            "correct": k,
            "n": n,
            "accuracy": k / n,
            "wilson95": wilson(k, n),
            "per_split": {s: sum(i["correct"] for i in a["items"] if i["split"] == s) for s in SPLITS},
            "cost": a["cost"],
            "dtype": a["identity"]["runtime"]["dtype"] if a.get("identity") else None,
            "identity_digest": a.get("identity_digest"),
            "shots": a.get("shots"),
            "selection": a.get("selection"),
            "ws2_determinism": a.get("ws2_determinism"),
            "lifecycle_cpu_s": {
                str(q): a["cost"]["one_time_s"] + q * a["cost"]["per_query_s"] for q in (1_000, 100_000)
            },
            "status": "exploratory (A4.1)" if name in EXPLORATORY else "registered (A4)",
        }
    pairs = {"E1": ("L-R", "S-LR-s0"), "E2": ("S-LR-q-s0", "S-LR-s0"), "E3": ("L-R-q", "L-R")}
    tests = {k: mcnemar(ok(arms[a]), ok(arms[b])) for k, (a, b) in pairs.items()}
    adj = holm({k: t["p"] for k, t in tests.items()})
    for k, (a, b) in pairs.items():
        hi = a if acc[a] > acc[b] else b if acc[b] > acc[a] else None
        res["confirmatory"][k] = {
            "a": a,
            "b": b,
            "acc_a": acc[a],
            "acc_b": acc[b],
            **tests[k],
            **adj[k],
            "higher": hi,
            "interpretation": f"significant: {hi} is more accurate" if adj[k]["significant"] else "not distinguished",
        }
    for seed in (1, 2):
        res["secondary"][f"E1-s{seed}"] = mcnemar(ok(arms["L-R"]), ok(arms[f"S-LR-s{seed}"]))
        res["secondary"][f"E2-s{seed}"] = mcnemar(ok(arms[f"S-LR-q-s{seed}"]), ok(arms[f"S-LR-s{seed}"]))
    res["decision"] = recommend(arms, acc, FLOOR)
    res["sensitivity"] = {str(f): recommend(arms, acc, f) for f in SENSITIVITY}
    for name in EXPLORATORY:
        if name in arms:
            ref = "S-LR-s0" if name.startswith("S-") else "L-R"
            res["exploratory"][name] = {
                "vs": ref,
                **mcnemar(ok(arms[name]), ok(arms[ref])),
                "accuracy": acc[name],
                "would_meet_floor": acc[name] >= FLOOR,
                "note": "chosen after the smoke run; not eligible for recommendation",
            }
    out.write_text(json.dumps(res, indent=1) + "\n")
    for name, v in res["arms"].items():
        c = v["cost"]
        print(
            f"{name:12s} {v['correct']:3d}/{v['n']} {c['per_query_s']:.3f}s/q rss {c['rss_after_setup_mb']:.0f}MB "
            f"weights {c['weight_bytes'] / 1e9:.2f}GB one-time {c['one_time_s']:.0f}s {v['ws2_determinism'] or ''}"
        )
    for k, c in res["confirmatory"].items():
        print(k, c["a"], "vs", c["b"], round(c["p"], 5), round(c["p_holm"], 5), c["interpretation"])
    print("decision", res["decision"])
    print("sensitivity", res["sensitivity"])


if __name__ == "__main__":
    main()
