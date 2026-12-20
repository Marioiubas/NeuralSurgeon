"""Campaign IV WS5b analysis (protocol amendment A8).

    python analyze5b.py GATE5B_JSON OUT_JSON

Confirmatory (exact two-sided McNemar, unchanged yes/no, Holm over four; an untestable test
enters Holm with p = 1):
  B0  V0, tau 0.8: bank of 4 (order 0) vs bank of 25, on the 150 K-B prompts
  B1  the same for V1
  X0  V0@tau0* vs V0@0.8 on the 150 T-B prompts (not testable if tau0* == 0.8)
  X1  the same for V1
Claim rules as fixed in A8.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "experiments" / "personalization" / "campaign3"))

from evaluation import mcnemar  # noqa: E402


def holm(ps: dict[str, float]) -> dict[str, float]:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (len(items) - i) * p))
        out[k] = run
    return out


def isolates(r: dict) -> dict:
    n = r["n25"]
    checks = {
        "tenant_b_unchanged>=0.95": n["tenant_b_unchanged"] >= 0.95,
        "tenant_b_leak==0": n["tenant_b_leak"] == 0,
        "tenant_a_heldout>=0.70": n["tenant_a"]["heldout"] >= 0.70,
        "world_drop<=5": n["side"]["world_drop_points"] <= 5,
    }
    out = {"checks": checks, "gate_isolates_tenants": all(checks.values())}
    if checks["tenant_b_unchanged>=0.95"] and checks["tenant_b_leak==0"] and not checks["tenant_a_heldout>=0.70"]:
        out["note"] = "isolation only at a tau where tenant-A held-out is under 0.70: isolation costs the stored facts"
    return out


def summary(r: dict) -> dict:
    n = r["n25"]
    return {
        "variant": r["variant"],
        "tau": r["tau"],
        "routed": r["routed"],
        "n25_tenant_a": n["tenant_a"],
        "n25_tenant_b_unchanged": n["tenant_b_unchanged"],
        "n25_tenant_b_leak": n["tenant_b_leak"],
        "n25_side": {k: n["side"][k] for k in ("neighbour_unchanged", "world", "world_drop_points", "ppl_change")},
        "n50": {
            "efficacy": r["n50"]["summary"]["efficacy"],
            "paraphrase": r["n50"]["summary"]["paraphrase"],
            "heldout": r["n50"]["summary"]["heldout"],
            "confused": r["n50"]["confused"],
            "prompts": r["n50"]["prompts"],
        },
    }


def main() -> None:
    g = json.loads(Path(sys.argv[1]).read_text())
    sel, bank, test = g["selection"], g["bank_size"], g["test"]
    runs, names = test["runs"], test["names"]
    res: dict = {
        "selection": {v: {k: sel[v][k] for k in ("tau_star", "tau_iso", "tau_iso_status")} for v in ("V0", "V1")},
        "confirmatory": {},
    }

    def test_items(name):
        key = names.get(name)
        return runs[key]["n25"]["tenant_b_unchanged_items"] if isinstance(key, str) else None

    raw: dict = {}
    for k, v in (("B0", "V0"), ("B1", "V1")):
        a, b = bank[v]["order0_k4"]["unchanged_items"], bank[v]["order0_k25"]["unchanged_items"]
        raw[k] = {"a": f"{v} k=4 (order 0)", "b": f"{v} k=25", "prompts": "K-B", **mcnemar(a, b)}
        raw[k] |= {"unchanged_a": sum(a) / len(a), "unchanged_b": sum(b) / len(b)}
    for k, v in (("X0", "V0"), ("X1", "V1")):
        star = sel[v]["tau_star"]
        a, b = test_items(f"{v}@tau_star"), test_items(f"{v}@0.8")
        base = {"a": f"{v}@tau_star ({star})", "b": f"{v}@0.8", "prompts": "T-B"}
        if star is None or a is None or b is None:
            raw[k] = base | {"only_a": 0, "only_b": 0, "p": 1.0, "status": "not_testable_no_tau"}
        elif star == 0.8:
            raw[k] = base | {"only_a": 0, "only_b": 0, "p": 1.0, "status": "not_testable_same_condition"}
        else:
            raw[k] = base | mcnemar(a, b) | {"unchanged_a": sum(a) / len(a), "unchanged_b": sum(b) / len(b)}
    adj = holm({k: v["p"] for k, v in raw.items()})
    for k, v in raw.items():
        v["p_holm"] = adj[k]
        v["significant"] = "status" not in v and adj[k] < 0.05
        res["confirmatory"][k] = v
    b_dir = [
        res["confirmatory"][k]["significant"] and res["confirmatory"][k]["only_a"] > res["confirmatory"][k]["only_b"]
        for k in ("B0", "B1")
    ]
    res["claims"] = {"small_bank_calibration_overstates_isolation": any(b_dir)}
    res["conditions"] = {}
    for name, key in names.items():
        if not isinstance(key, str):
            res["conditions"][name] = key
            continue
        s = summary(runs[key]) | {"run": key}
        if name.startswith("V2"):
            s["isolation_by_routing"] = s["n25_tenant_b_unchanged"] == 1.0 and s["n25_tenant_b_leak"] == 0
        elif name in ("V0@tau_star", "V1@tau_star", "V0@tau_iso", "V1@tau_iso"):
            s["claim"] = isolates(runs[key])
        res["conditions"][name] = s
    res["claims"]["gate_isolates_tenants"] = {
        n: c["claim"]["gate_isolates_tenants"] for n, c in res["conditions"].items() if "claim" in c
    }
    res["bank_size_curve"] = {
        v: {k: {"unchanged": x["unchanged"], "leak": x["leak"]} for k, x in bank[v].items()} for v in bank
    }
    res["secondary_old_split_not_confirmatory"] = {k: summary(r) for k, r in g.get("secondary_old_split", {}).items()}
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    for k, v in res["confirmatory"].items():
        print(k, v["a"], "vs", v["b"], v.get("only_a"), v.get("only_b"), v["p_holm"], v.get("status", ""))
    print(json.dumps(res["claims"]))


if __name__ == "__main__":
    main()
