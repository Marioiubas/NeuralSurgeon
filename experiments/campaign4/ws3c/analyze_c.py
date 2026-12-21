"""Campaign IV WS3c analysis (protocol amendment A11).

    python analyze_c.py WS3_RAW WS3C_RAW OUT_JSON

H1-H3 with Holm; the fixed-reference decision rule; secondary floors, seeds, lifecycle cost and
the WS3b (most-accurate-arm) rule on the same candidates, for comparison only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "personalization" / "campaign3"))
from evaluation import mcnemar, wilson  # noqa: E402

FLOOR, SENSITIVITY, TIE, ALPHA = 0.80, (0.70, 0.90), 0.15, 0.05
REFERENCE = "L-R"
CANDIDATES = ["S-LR-bf16-s0", "L-R-bf16", "L-LR-s0", "L-LR-bf16-s0"]
TESTS = {
    "H1": ("L-LR-s0", "L-R"),
    "H2": ("L-LR-s0", "S-LR-s0"),
    "H3": ("L-LR-bf16-s0", "L-LR-s0"),
}
SECONDARY = {
    "H1-s1": ("L-LR-s1", "L-R"),
    "H1-s2": ("L-LR-s2", "L-R"),
    "H2-s1": ("L-LR-s1", "S-LR-s1"),
    "H2-s2": ("L-LR-s2", "S-LR-s2"),
    "H3-s1": ("L-LR-bf16-s1", "L-LR-s1"),
    "H3-s2": ("L-LR-bf16-s2", "L-LR-s2"),
}


def holm(ps: dict[str, float]) -> dict[str, float]:
    order = sorted(ps, key=ps.get)
    m, out, run = len(order), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def ok(arm: dict) -> dict[str, bool]:
    return {i["id"]: bool(i["correct"]) for i in arm["items"]}


def paired(a: dict, b: dict) -> dict:
    ra, rb = ok(a), ok(b)
    ids = sorted(ra)
    if ids != sorted(rb):
        raise SystemExit("arms are not paired on the same items")
    x, y = [ra[i] for i in ids], [rb[i] for i in ids]
    m = mcnemar(x, y)
    return {
        "n": len(ids),
        "correct_a": sum(x),
        "correct_b": sum(y),
        "only_a": m["only_a"],
        "only_b": m["only_b"],
        "p": m["p"],
    }


def fixed_rule(arms: dict, acc: dict, floor: float) -> dict:
    tests = {a: paired(arms[a], arms[REFERENCE]) for a in CANDIDATES}
    ph = holm({a: t["p"] for a, t in tests.items()})
    acceptable = []
    for a in CANDIDATES:
        worse = ph[a] < ALPHA and tests[a]["only_b"] > tests[a]["only_a"]
        tests[a]["p_holm"] = ph[a]
        tests[a]["significantly_worse"] = worse
        if acc[a] >= floor and not worse:
            acceptable.append(a)
    if not acceptable:
        return {"floor": floor, "reference": REFERENCE, "tests": tests, "acceptable": [], "recommended": None}
    fastest = min(arms[a]["cost"]["per_query_s"] for a in acceptable)
    tied = [a for a in acceptable if arms[a]["cost"]["per_query_s"] <= fastest * (1 + TIE)]
    rec = min(tied, key=lambda a: arms[a]["cost"]["rss_after_setup_mb"])
    return {
        "floor": floor,
        "reference": REFERENCE,
        "tests": tests,
        "acceptable": acceptable,
        "speed_tied": tied,
        "recommended": rec,
    }


def best_arm_rule(arms: dict, acc: dict, floor: float) -> dict:
    """The WS3b rule (reference = most accurate candidate, uncorrected), for comparison only."""
    pool = [*CANDIDATES, REFERENCE]
    best = max(pool, key=lambda a: acc[a])
    acceptable = []
    for a in CANDIDATES:
        t = paired(arms[a], arms[best]) if a != best else None
        worse = t is not None and t["p"] < ALPHA and t["only_b"] > t["only_a"]
        if acc[a] >= floor and not worse:
            acceptable.append(a)
    if not acceptable:
        return {"floor": floor, "most_accurate": best, "acceptable": [], "recommended": None}
    fastest = min(arms[a]["cost"]["per_query_s"] for a in acceptable)
    tied = [a for a in acceptable if arms[a]["cost"]["per_query_s"] <= fastest * (1 + TIE)]
    rec = min(tied, key=lambda a: arms[a]["cost"]["rss_after_setup_mb"])
    return {"floor": floor, "most_accurate": best, "acceptable": acceptable, "recommended": rec}


def main() -> None:
    ws3_raw, raw, dst = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    arms = {p.stem: json.loads(p.read_text()) for p in ws3_raw.glob("*.json")}
    new = {p.stem: json.loads(p.read_text()) for p in raw.glob("*.json") if not p.stem.startswith("train-")}
    trains = {p.stem: json.loads(p.read_text()) for p in raw.glob("train-*.json")}
    arms.update(new)  # the re-timed bf16 arms and the 1.5B adapter arms come from this batch
    needed = {*CANDIDATES, REFERENCE, *(x for t in TESTS.values() for x in t)}
    missing = sorted(a for a in needed if a not in arms)
    out: dict = {"protocol": "CAMPAIGN_IV_PROTOCOL.md A11", "missing_arms": missing}
    acc = {a: sum(ok(v).values()) / len(v["items"]) for a, v in arms.items() if v.get("items")}
    out["arms"] = {
        a: {
            "correct": sum(ok(arms[a]).values()),
            "n": len(arms[a]["items"]),
            "accuracy": acc[a],
            "wilson95": wilson(sum(ok(arms[a]).values()), len(arms[a]["items"])),
            "per_query_s": arms[a]["cost"]["per_query_s"],
            "rss_after_setup_mb": arms[a]["cost"]["rss_after_setup_mb"],
            "peak_rss_mb": arms[a]["cost"]["peak_rss_mb"],
            "weight_bytes": arms[a]["cost"]["weight_bytes"],
            "one_time_s": arms[a]["cost"]["one_time_s"],
            "timed_in": "WS3c" if a in new else "earlier batch",
            "determinism": arms[a].get("ws3b_determinism"),
        }
        for a in sorted(acc)
    }
    out["training"] = {
        k: {
            x: v[x]
            for x in (
                "train_s",
                "train_loss",
                "eval_loss",
                "train_ok",
                "findings",
                "artifacts",
                "adapter_bytes",
                "peak_rss_mb",
            )
        }
        for k, v in trains.items()
    }
    if missing:
        out["status"] = "incomplete: missing arms; no tests or decision computed"
        dst.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
        print(out["status"], missing)
        return
    conf = {t: paired(arms[a], arms[b]) | {"a": a, "b": b} for t, (a, b) in TESTS.items()}
    ph = holm({t: c["p"] for t, c in conf.items()})
    for t, c in conf.items():
        c["p_holm"] = ph[t]
        c["significant"] = ph[t] < ALPHA
        c["result"] = (
            f"{c['a'] if c['only_a'] > c['only_b'] else c['b']} more accurate"
            if c["significant"]
            else "not distinguished (not equivalence)"
        )
    out["confirmatory"] = conf
    out["secondary_tests"] = {
        t: paired(arms[a], arms[b]) | {"a": a, "b": b} for t, (a, b) in SECONDARY.items() if a in arms and b in arms
    }
    out["decision"] = fixed_rule(arms, acc, FLOOR)
    out["sensitivity"] = {str(f): fixed_rule(arms, acc, f) for f in SENSITIVITY}
    out["ws3b_rule_for_comparison"] = best_arm_rule(arms, acc, FLOOR)
    out["lifecycle_cpu_s"] = {
        a: {str(n): arms[a]["cost"]["one_time_s"] + n * arms[a]["cost"]["per_query_s"] for n in (1_000, 100_000)}
        for a in [*CANDIDATES, REFERENCE]
    }
    out["status"] = "complete"
    dst.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    for t, c in conf.items():
        print(
            t, c["a"], c["correct_a"], "vs", c["b"], c["correct_b"], c["only_a"], c["only_b"], c["p_holm"], c["result"]
        )
    print("recommended:", out["decision"]["recommended"], "acceptable:", out["decision"]["acceptable"])
    print("WS3b rule would give:", out["ws3b_rule_for_comparison"]["recommended"])


if __name__ == "__main__":
    main()
