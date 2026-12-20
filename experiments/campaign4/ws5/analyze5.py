"""Campaign IV WS5 analysis (protocol amendment A7).

    python analyze5.py GATE5_JSON OUT_JSON

W1: V0 at its calibrated tau vs V0 at 0.7; W2: V1 at its calibrated tau vs V0 at its
calibrated tau. Exact two-sided McNemar on the 150 paired tenant-B prompts (unchanged yes/no),
N = 25 with tenant A loaded; Holm over the two. Claim rule as fixed in A7.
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
    return {"checks": checks, "gate_isolates_tenants": all(checks.values())}


def main() -> None:
    g = json.loads(Path(sys.argv[1]).read_text())
    t, sel = g["test"], g["selection"]
    v0, v1 = sel["V0"]["chosen"], sel["V1"]["chosen"]

    def items(name):
        return t[name]["n25"]["tenant_b_unchanged_items"]

    res: dict = {"selected_tau": {"V0": v0, "V1": v1}, "confirmatory": {}, "conditions": {}}
    pairs = {"W1": (f"V0@{v0}", "V0@0.7"), "W2": (f"V1@{v1}", f"V0@{v0}")}
    raw = {}
    for k, (a, b) in pairs.items():
        if a == b:
            raw[k] = {"a": a, "b": b, "only_a": 0, "only_b": 0, "p": 1.0, "status": "same condition"}
        else:
            raw[k] = {"a": a, "b": b, **mcnemar(items(a), items(b))}
    adj = holm({k: v["p"] for k, v in raw.items()})
    for k, v in raw.items():
        ua, ub = sum(items(v["a"])) / 150, sum(items(v["b"])) / 150
        v |= {"p_holm": adj[k], "significant": adj[k] < 0.05, "unchanged_a": ua, "unchanged_b": ub}
        v["interpretation"] = (
            f"significant: {'a' if ua > ub else 'b'} keeps more tenant-B answers unchanged"
            if v["significant"]
            else "not distinguished"
        )
        res["confirmatory"][k] = v
    for name, r in t.items():
        if "n25" not in r:
            res["conditions"][name] = r
            continue
        res["conditions"][name] = {
            "variant": r["variant"],
            "tau": r["tau"],
            "routed": r["routed"],
            "n25_tenant_a": r["n25"]["tenant_a"],
            "n25_tenant_b_unchanged": r["n25"]["tenant_b_unchanged"],
            "n25_tenant_b_leak": r["n25"]["tenant_b_leak"],
            "n25_side": {
                k: r["n25"]["side"][k] for k in ("neighbour_unchanged", "world", "world_drop_points", "ppl_change")
            },
            "n50": r["n50"],
            **(
                {"claim": isolates(r)}
                if not r["routed"]
                else {"claim": {"isolation_by_routing": r["n25"]["tenant_b_unchanged"] >= 0.95}}
            ),
        }
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1) + "\n")
    print("tau", res["selected_tau"])
    for k, v in res["confirmatory"].items():
        print(
            k,
            v["a"],
            round(v["unchanged_a"], 3),
            "vs",
            v["b"],
            round(v["unchanged_b"], 3),
            v["p"],
            v["p_holm"],
            v["interpretation"],
        )
    for n, c in res["conditions"].items():
        if "n25_tenant_a" in c:
            print(
                n,
                "A",
                {k: round(c["n25_tenant_a"][k], 3) for k in ("efficacy", "paraphrase", "heldout")},
                "B unch",
                round(c["n25_tenant_b_unchanged"], 3),
                "leak",
                c["n25_tenant_b_leak"],
                "world drop",
                c["n25_side"]["world_drop_points"],
                "n50",
                {k: round(c["n50"]["summary"][k], 3) for k in ("efficacy", "heldout")},
                "conf",
                round(c["n50"]["confusion"], 3),
                c["claim"],
            )


if __name__ == "__main__":
    main()
