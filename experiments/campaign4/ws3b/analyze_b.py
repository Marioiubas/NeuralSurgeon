"""Campaign IV WS3b analysis (protocol amendment A6).

    python analyze_b.py WS3_RAW WS3B_RAW OUT_JSON

Q1-Q4: exact two-sided McNemar of each int8 arm against its fp32 counterpart from WS3, Holm.
Decision: the A4 rule (WS3's `recommend`, unchanged) over the WS3 and WS3b eligible arms.
The fp32 arms take their per-query times from this batch's references (A6).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws3"))

import analyze as ws3a  # noqa: E402  (WS3 analysis: holm, recommend, mcnemar, wilson)

NEW = (
    "S-LR-ref-s0",
    *(f"S-LR-{s}-s{k}" for k in (0, 1, 2) for s in ("w8", "w8a8", "bf16")),
    "L-R-ref",
    "L-R-w8",
    "L-R-w8a8",
    "L-R-bf16",
)
ELIGIBLE = (*ws3a.ELIGIBLE, "S-LR-w8-s0", "S-LR-w8a8-s0", "S-LR-bf16-s0", "L-R-w8", "L-R-w8a8", "L-R-bf16")


def main() -> None:
    ws3_raw, raw, out = (Path(x) for x in sys.argv[1:4])
    old = {p.stem: json.loads(p.read_text()) for p in ws3_raw.glob("*.json")}
    new = {p.stem: json.loads(p.read_text()) for p in raw.glob("*.json")}
    missing = [a for a in NEW if a not in new]
    if missing:
        raise SystemExit(f"missing registered arms: {missing}")
    ok = ws3a.ok
    res: dict = {"arms": {}, "confirmatory": {}, "secondary": {}}
    for name in NEW:
        a = new[name]
        k = sum(ok(a))
        res["arms"][name] = {
            "correct": k,
            "n": len(a["items"]),
            "accuracy": k / len(a["items"]),
            "wilson95": ws3a.wilson(k, len(a["items"])),
            "per_split": {s: sum(i["correct"] for i in a["items"] if i["split"] == s) for s in ws3a.SPLITS},
            "scheme": a["scheme"],
            "cost": a["cost"],
            "identity_digest": a["identity_digest"],
            "ws3_determinism": a.get("ws3_determinism"),
            "lifecycle_cpu_s": {
                str(q): a["cost"]["one_time_s"] + q * a["cost"]["per_query_s"] for q in (1_000, 100_000)
            },
        }
    pairs = {
        "Q1": ("S-LR-w8-s0", "S-LR-s0"),
        "Q2": ("S-LR-w8a8-s0", "S-LR-s0"),
        "Q3": ("L-R-w8", "L-R"),
        "Q4": ("L-R-w8a8", "L-R"),
    }
    tests = {k: ws3a.mcnemar(ok(new[a]), ok(old[b])) for k, (a, b) in pairs.items()}
    adj = ws3a.holm({k: t["p"] for k, t in tests.items()})
    for k, (a, b) in pairs.items():
        ka, kb = sum(ok(new[a])), sum(ok(old[b]))
        res["confirmatory"][k] = {
            "int8": a,
            "fp32": b,
            "correct_int8": ka,
            "correct_fp32": kb,
            **tests[k],
            **adj[k],
            "interpretation": (
                f"significant: {'fp32' if kb > ka else 'int8'} more accurate"
                if adj[k]["significant"]
                else "not distinguished"
            ),
        }
    for k in (1, 2):
        for s in ("w8", "w8a8", "bf16"):
            res["secondary"][f"S-LR-{s}-s{k} vs S-LR-s{k}"] = ws3a.mcnemar(
                ok(new[f"S-LR-{s}-s{k}"]), ok(old[f"S-LR-s{k}"])
            )
    res["secondary"]["S-LR-bf16-s0 vs S-LR-s0"] = ws3a.mcnemar(ok(new["S-LR-bf16-s0"]), ok(old["S-LR-s0"]))
    res["secondary"]["L-R-bf16 vs L-R"] = ws3a.mcnemar(ok(new["L-R-bf16"]), ok(old["L-R"]))
    # decision: WS3 accuracy records, with fp32 per-query costs replaced by this batch's references
    arms = {a: copy.deepcopy(old[a]) for a in ws3a.ELIGIBLE}
    arms["S-LR-s0"]["cost"] = new["S-LR-ref-s0"]["cost"]
    arms["L-R"]["cost"] = new["L-R-ref"]["cost"]
    for a in ELIGIBLE:
        if a not in arms:
            arms[a] = new[a]
    acc = {a: sum(ok(arms[a])) / len(arms[a]["items"]) for a in ELIGIBLE}
    ws3a.ELIGIBLE = ELIGIBLE  # the A4 rule, applied to the A6 arm set
    res["decision"] = ws3a.recommend(arms, acc, ws3a.FLOOR)
    res["sensitivity"] = {str(f): ws3a.recommend(arms, acc, f) for f in ws3a.SENSITIVITY}
    res["decision_inputs"] = {
        a: {
            "accuracy": acc[a],
            "per_query_s": arms[a]["cost"]["per_query_s"],
            "rss": arms[a]["cost"]["rss_after_setup_mb"],
        }
        for a in ELIGIBLE
    }
    out.write_text(json.dumps(res, indent=1) + "\n")
    for n, v in res["arms"].items():
        c = v["cost"]
        print(
            f"{n:14s} {v['correct']:3d}/{v['n']} {c['per_query_s']:.3f}s/q rss {c['rss_after_setup_mb']:.0f}MB "
            f"weights {c['weight_bytes'] / 1e9:.2f}GB {v['ws3_determinism'] or ''}"
        )
    for k, c in res["confirmatory"].items():
        print(
            k,
            c["int8"],
            c["correct_int8"],
            "vs",
            c["fp32"],
            c["correct_fp32"],
            c["p"],
            c["p_holm"],
            c["interpretation"],
        )
    print("decision", res["decision"])
    print("sensitivity", res["sensitivity"])


if __name__ == "__main__":
    main()
