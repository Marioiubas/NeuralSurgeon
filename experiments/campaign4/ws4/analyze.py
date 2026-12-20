"""Campaign IV WS4 analysis (protocol amendment A3).

    python analyze.py OUT_DIR      # reads OUT_DIR/raw/*.json, writes OUT_DIR/analysis.json

Confirmatory: K1-K3, surgery vs rollback per fault, exact two-sided Wilcoxon signed-rank on
paired final validation loss, n = 10, Holm over the three. Everything else is secondary.

Implementation choices for the test, fixed before the test seeds ran:
- a non-finite (null) L is replaced by a value larger than every finite L in the study, so
  it ranks worst;
- zero differences are dropped (Wilcoxon's convention); tied |d| get average ranks;
- the null distribution is enumerated exactly over all 2^n sign assignments.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

FAULTS = ("lr_spike", "input_scale", "dead_layer")
RESPONSES = ("none", "rollback", "lr_cut", "surgery")
SEEDS = tuple(range(10))


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    r = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def wilcoxon_exact(d: list[float]) -> dict:
    """Two-sided exact signed-rank test. d = a - b; W+ is the rank sum of positive d."""
    nz = [x for x in d if x != 0]
    n = len(nz)
    if n == 0:
        return {"n_nonzero": 0, "w_plus": None, "p": 1.0, "status": "all_differences_zero"}
    r = ranks([abs(x) for x in nz])
    w = sum(ri for ri, x in zip(r, nz, strict=True) if x > 0)
    mean = sum(r) / 2
    dev = abs(w - mean)
    hits = 0
    for signs in itertools.product((0, 1), repeat=n):
        s = sum(ri for ri, sg in zip(r, signs, strict=True) if sg)
        if abs(s - mean) >= dev - 1e-9:
            hits += 1
    return {"n_nonzero": n, "w_plus": w, "expected_w_plus": mean, "p": hits / 2**n, "status": "ok"}


def holm(ps: dict[str, float]) -> dict[str, float]:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def main() -> None:
    out = Path(sys.argv[1])
    raw = out / "raw"
    cal = json.loads((out / "calibration.json").read_text())
    R = {}
    for f in raw.glob("*.json"):
        r = json.loads(f.read_text())
        R[(r["seed"], r["fault"], r["response"])] = r
    clean = {s: R[(s, None, "none")]["final_val_loss"] for s in SEEDS}
    finite = [r["final_val_loss"] for r in R.values() if r["final_val_loss"] is not None]
    worst = max(finite) * 10 + 1.0

    def L(s, fault, resp):
        v = R[(s, fault, resp)]["final_val_loss"]
        return worst if v is None else v

    def recovered(s, fault, resp):
        v = R[(s, fault, resp)]["final_val_loss"]
        return v is not None and clean[s] is not None and v <= 1.05 * clean[s]

    res: dict = {
        "calibration": {f: cal["faults"][f] for f in FAULTS},
        "clean": {"final_val_loss": clean, "final_val_acc": {s: R[(s, None, "none")]["final_val_acc"] for s in SEEDS}},
        "arms": {},
        "confirmatory": {},
        "secondary": {},
    }
    for fault in FAULTS:
        res["arms"][fault] = {}
        for resp in RESPONSES:
            rs = [R[(s, fault, resp)] for s in SEEDS]
            losses = [r["final_val_loss"] for r in rs]
            fin = [x for x in losses if x is not None]
            res["arms"][fault][resp] = {
                "final_val_loss": losses,
                "mean_final_val_loss_finite": sum(fin) / len(fin) if fin else None,
                "n_non_finite": sum(x is None for x in losses),
                "final_val_acc": [r["final_val_acc"] for r in rs],
                "recovered": sum(recovered(s, fault, resp) for s in SEEDS),
                "extra_steps": [r["extra_steps"] for r in rs],
                "wall_s_mean": sum(r["wall_s"] for r in rs) / len(rs),
                "surgery_ok": [r["surgery"]["ok"] for r in rs] if resp == "surgery" else None,
            }
    raw_p = {}
    for i, fault in enumerate(FAULTS, 1):
        d = [L(s, fault, "surgery") - L(s, fault, "rollback") for s in SEEDS]
        t = wilcoxon_exact(d)
        t["differences_surgery_minus_rollback"] = d
        t["median_difference"] = sorted(d)[len(d) // 2 - 1 : len(d) // 2 + 1]
        res["confirmatory"][f"K{i}"] = {"fault": fault, **t}
        raw_p[f"K{i}"] = t["p"]
    adj = holm(raw_p)
    for k, v in adj.items():
        c = res["confirmatory"][k]
        c["p_holm"] = v
        c["significant"] = v < 0.05
        fault = c["fault"]
        lower = "surgery" if sum(c["differences_surgery_minus_rollback"]) < 0 else "rollback"
        both = res["arms"][fault]["surgery"]["recovered"] >= 9 and res["arms"][fault]["rollback"]["recovered"] >= 9
        c["interpretation"] = (
            f"significant: {lower} has the lower final validation loss"
            if c["significant"]
            else "surgery and rollback were not distinguished"
        )
        c["claim_as_well_as_rollback_without_recomputation"] = bool(
            both and not (c["significant"] and lower == "rollback")
        )
        c["claim_note"] = "not a test of equivalence"
    for fault in FAULTS:
        sec = {}
        for other in ("none", "lr_cut"):
            d = [L(s, fault, "surgery") - L(s, fault, other) for s in SEEDS]
            sec[f"surgery_vs_{other}"] = {**wilcoxon_exact(d), "sum_difference": sum(d), "uncorrected": True}
        dets = [R[(s, fault, "none")].get("detection", {}) for s in SEEDS]
        sec["detection"] = {
            "detected": sum(1 for x in dets if x.get("latency") is not None),
            "latencies": [x.get("latency") for x in dets],
            "detectors": [x.get("detector") for x in dets],
        }
        rb = res["arms"][fault]["rollback"]
        sec["rollback_compute"] = {
            "extra_steps": rb["extra_steps"],
            "extra_fraction_of_T": [e / 1500 for e in rb["extra_steps"]],
        }
        res["secondary"][fault] = sec
    (out / "analysis.json").write_text(json.dumps(res, indent=1) + "\n")
    for k, c in res["confirmatory"].items():
        print(
            k,
            c["fault"],
            "p",
            round(c["p"], 4),
            "holm",
            round(c["p_holm"], 4),
            c["interpretation"],
            "| claim:",
            c["claim_as_well_as_rollback_without_recomputation"],
        )
    for f in FAULTS:
        print(f, {r: res["arms"][f][r]["recovered"] for r in RESPONSES}, res["secondary"][f]["detection"]["detected"])


if __name__ == "__main__":
    main()
