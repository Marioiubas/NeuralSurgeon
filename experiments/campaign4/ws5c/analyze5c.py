"""Campaign IV WS5c analysis (protocol amendment A9).

    python analyze5c.py SCALE5C_JSON OUT_JSON

Confirmatory tests D1-D3, C1, C2: exact two-sided McNemar on paired prompts (a hit is a Probe
answer match), Holm over all five; a test that cannot be run enters Holm with p = 1 and is
reported with a status. Claims follow the A9 rules exactly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "experiments" / "personalization" / "campaign3"))

from evaluation import mcnemar  # noqa: E402

TESTS = {
    "D1": ("rome_seq", 25, "rome_seq", 50, 25),
    "D2": ("memit", 25, "memit", 50, 25),
    "D3": ("rome_local_seq", 25, "rome_local_seq", 50, 25),
    "C1": ("rome_local_seq", 50, "rome_seq", 50, 50),
    "C2": ("gated", 50, "rome_local_seq", 50, 50),
}


def holm(ps: dict[str, float]) -> dict[str, float]:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (len(items) - i) * p))
        out[k] = run
    return out


def flat(arms: dict, arm: str, n: int, first: int) -> list[bool] | None:
    r = arms.get(arm, {}).get("scaling", {}).get(str(n))
    if r is None:
        return None
    return [h for fact in r["hits"][:first] for h in fact]


def rate(xs: list[bool]) -> float:
    return sum(xs) / len(xs)


def main() -> None:
    g = json.loads(Path(sys.argv[1]).read_text())
    arms = g["arms"]
    tests, ps = {}, {}
    for name, (a_arm, a_n, b_arm, b_n, first) in TESTS.items():
        a, b = flat(arms, a_arm, a_n, first), flat(arms, b_arm, b_n, first)
        t = {"a": f"{a_arm}@{a_n}", "b": f"{b_arm}@{b_n}", "facts": first}
        if a is None or b is None or len(a) != len(b):
            t |= {"status": "not_testable_missing_arm", "p": 1.0}
        else:
            t |= mcnemar(a, b) | {"prompts": len(a), "hit_rate_a": rate(a), "hit_rate_b": rate(b), "status": "ok"}
        tests[name], ps[name] = t, t["p"]
    for k, p in holm(ps).items():
        tests[k]["p_holm"] = p
        tests[k]["significant"] = tests[k]["status"] == "ok" and p < 0.05

    def direction(t):  # which side has more hits among discordant prompts
        if not t["significant"]:
            return None
        return "a" if t["only_a"] > t["only_b"] else "b"

    claims = {}
    for name, arm in (("D1", "rome_seq"), ("D2", "memit"), ("D3", "rome_local_seq")):
        d = direction(tests[name])
        claims[f"interference_grows_25_to_50:{arm}"] = {
            "a": "claimed (N=25 has more hits on the first 25 facts)",
            "b": "significant in the other direction (N=50 has more hits on the first 25 facts)",
            None: "not claimed (not significant)",
        }[d]
    d = direction(tests["C1"])
    claims["locality_covariance_reduces_interference_at_50"] = {
        "a": "claimed",
        "b": "not claimed: significant in favour of plain sequential ROME",
        None: "not claimed (not significant)",
    }[d]
    d = direction(tests["C2"])
    claims["gated_vs_best_weight_edit_at_50"] = {
        "a": "gated memory recalls more than locality-preserving ROME at N=50",
        "b": "locality-preserving ROME recalls more than gated memory at N=50",
        None: "not distinguished (not significant; not a claim of equivalence)",
    }[d]

    table = {}
    for arm, r in arms.items():
        table[arm] = {}
        for n, s in r["scaling"].items():
            row = {k: s["summary"][k] for k in ("efficacy", "paraphrase", "heldout", "heldout_ci95", "prefix_efficacy")}
            row |= {
                k: s["side"][k] for k in ("neighbour_unchanged", "neighbour_leak", "world_drop_points", "ppl_change")
            }
            if "other_tenant_unchanged" in s["side"]:
                row |= {
                    "tenant_b_unchanged": s["side"]["other_tenant_unchanged"],
                    "tenant_b_leak": s["side"]["other_tenant_leak"],
                }
            table[arm][n] = row
    out = {
        "protocol": "CAMPAIGN_IV_PROTOCOL.md A9",
        "confirmatory": tests,
        "claims": claims,
        "scaling_table": table,
        "weights_untouched": g.get("weights_untouched"),
    }
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    for k, t in tests.items():
        print(k, t["a"], "vs", t["b"], t.get("only_a"), t.get("only_b"), t.get("p_holm"), t["status"])
    print(json.dumps(claims, indent=1))


if __name__ == "__main__":
    main()
