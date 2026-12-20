"""Campaign IV WS4b analysis (protocol amendment A5).

    python analyze_b.py OUT_DIR       # reads OUT_DIR/raw, writes OUT_DIR/analysis.json

Confirmatory, Holm over six: K1-K3 surgery vs rollback, K4-K6 surgery vs remove, per fault
(lr_spike, input_scale, dead_layer). Exact two-sided Wilcoxon signed-rank on per-seed final
validation accuracy differences, n = 10; zero differences dropped, ties average-ranked
(the WS4 implementation). A run whose loss went non-finite has accuracy null and ranks worst.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws4"))

from analyze import holm, wilcoxon_exact  # noqa: E402  (WS4's implementations)

FAULTS = ("lr_spike", "input_scale", "dead_layer")
RESPONSES = ("none", "remove", "rollback", "lr_cut", "surgery")
SEEDS = tuple(range(10, 20))
WORST = -1.0  # below any accuracy: a non-finite run ranks worst


def main() -> None:
    out = Path(sys.argv[1])
    R = {}
    for f in (out / "raw").glob("*.json"):
        r = json.loads(f.read_text())
        R[(r["seed"], r["fault"], r["response"])] = r
    clean = {s: R[(s, None, "none")]["final_val_acc"] for s in SEEDS}

    def acc(s, fault, resp):
        v = R[(s, fault, resp)]["final_val_acc"]
        return WORST if v is None else v

    def recovered(s, fault, resp):
        v = R[(s, fault, resp)]["final_val_acc"]
        return v is not None and v >= clean[s] - 0.01

    res: dict = {"clean": {"final_val_acc": clean}, "arms": {}, "confirmatory": {}, "secondary": {}}
    for fault in FAULTS:
        res["arms"][fault] = {}
        for resp in RESPONSES:
            rs = [R[(s, fault, resp)] for s in SEEDS]
            accs = [r["final_val_acc"] for r in rs]
            fin = [x for x in accs if x is not None]
            res["arms"][fault][resp] = {
                "final_val_acc": accs,
                "mean_acc_finite": sum(fin) / len(fin) if fin else None,
                "n_non_finite": sum(x is None for x in accs),
                "recovered": sum(recovered(s, fault, resp) for s in SEEDS),
                "final_val_loss": [r["final_val_loss"] for r in rs],
                "min_val_loss_last_250": [r["min_val_loss_last_250"] for r in rs],
                "extra_steps": [r["extra_steps"] for r in rs],
                "wall_s_mean": sum(r["wall_s"] for r in rs) / len(rs),
                "surgery_ok": [all(x["ok"] for x in r["surgery"]) for r in rs] if resp == "surgery" else None,
            }
    tests = {}
    for i, fault in enumerate(FAULTS):
        for k, other in ((f"K{i + 1}", "rollback"), (f"K{i + 4}", "remove")):
            d = [acc(s, fault, "surgery") - acc(s, fault, other) for s in SEEDS]
            tests[k] = {"fault": fault, "vs": other, "differences_surgery_minus_other": d, **wilcoxon_exact(d)}
    adj = holm({k: t["p"] for k, t in tests.items()})
    for k, t in tests.items():
        t["p_holm"] = adj[k]
        t["significant"] = adj[k] < 0.05
        s = sum(t["differences_surgery_minus_other"])
        t["higher_accuracy"] = "surgery" if s > 0 else t["vs"] if s < 0 else None
        res["confirmatory"][k] = t
    claims = {}
    for i, fault in enumerate(FAULTS):
        k_rb, k_rm = res["confirmatory"][f"K{i + 1}"], res["confirmatory"][f"K{i + 4}"]
        both = res["arms"][fault]["surgery"]["recovered"] >= 9 and res["arms"][fault]["rollback"]["recovered"] >= 9
        claims[fault] = {
            "as_well_as_rollback_without_recomputation": bool(
                both and not (k_rb["significant"] and k_rb["higher_accuracy"] == "rollback")
            ),
            "adds_value_beyond_removing_fault": bool(k_rm["significant"] and k_rm["higher_accuracy"] == "surgery"),
            "note": "not a test of equivalence",
        }
    res["claims"] = claims
    for fault in FAULTS:
        sec = {}
        for other in ("none", "lr_cut"):
            d = [acc(s, fault, "surgery") - acc(s, fault, other) for s in SEEDS]
            sec[f"surgery_vs_{other}"] = {**wilcoxon_exact(d), "sum_difference": sum(d), "uncorrected": True}
        dets = [R[(s, fault, "none")].get("detection", {}) for s in SEEDS]
        sec["detection"] = {
            "detected": sum(1 for x in dets if x.get("latency") is not None),
            "latencies": [x.get("latency") for x in dets],
            "detectors": sorted({x.get("detector") for x in dets if x.get("detector")}),
        }
        res["secondary"][fault] = sec
    (out / "analysis.json").write_text(json.dumps(res, indent=1) + "\n")
    print("clean mean acc", sum(clean.values()) / len(clean))
    for f in FAULTS:
        for r in RESPONSES:
            a = res["arms"][f][r]
            print(
                f,
                r,
                "acc",
                a["mean_acc_finite"] and round(a["mean_acc_finite"], 4),
                "nonfin",
                a["n_non_finite"],
                "rec",
                a["recovered"],
                "extra",
                sorted(set(a["extra_steps"])),
            )
    for k, t in res["confirmatory"].items():
        print(
            k,
            t["fault"],
            "vs",
            t["vs"],
            "p",
            round(t["p"], 4),
            "holm",
            round(t["p_holm"], 4),
            t["significant"],
            t["higher_accuracy"],
        )
    print(json.dumps(claims, indent=1))


if __name__ == "__main__":
    main()
