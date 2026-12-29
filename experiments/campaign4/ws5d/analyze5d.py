"""Campaign IV WS5d analysis (protocol A10): E1-E4 with Holm, gate locality, descriptive dose table.

python analyze5d.py STEER5D_JSON OUT_JSON
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "personalization" / "campaign3"))
from evaluation import mcnemar  # noqa: E402

TESTS = {
    "E1": ("steer", "P1", "exact_ok"),
    "E2": ("steer", "base", "exact_ok"),
    "E3": ("steer", "random", "exact_ok"),
    "E4": ("steer", "P1", "strings_ok"),
}
GATE_BAR = 38  # of 40 fresh off-task prompts identical
FIRE_BAR = 0.9


def holm(ps: dict[str, float]) -> dict[str, float]:
    order = sorted(ps, key=ps.get)
    m, out, run = len(order), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    d = json.loads(src.read_text())
    arms = d.get("arms", {})
    conf = {}
    for t, (a, b, m) in TESTS.items():
        if a not in arms or b not in arms:
            conf[t] = {"a": a, "b": b, "measure": m, "status": "not_testable_missing_arm", "p": 1.0}
            continue
        ra = {r["id"]: r[m] for r in arms[a]["per_row"]}
        rb = {r["id"]: r[m] for r in arms[b]["per_row"]}
        ids = sorted(ra)
        assert ids == sorted(rb)
        x, y = [ra[i] for i in ids], [rb[i] for i in ids]
        mc = mcnemar(x, y)
        conf[t] = {
            "a": a,
            "b": b,
            "measure": m,
            "n": len(ids),
            "rate_a": sum(x) / len(x),
            "rate_b": sum(y) / len(y),
            "only_a": mc["only_a"],
            "only_b": mc["only_b"],
            "p": mc["p"],
            "status": "ok",
        }
    ph = holm({t: c["p"] for t, c in conf.items()})
    for t, c in conf.items():
        c["p_holm"] = ph[t]
        c["significant"] = c["status"] == "ok" and ph[t] < 0.05

    def direction(t):
        c = conf[t]
        if not c["significant"]:
            return None
        return c["a"] if c["only_a"] > c["only_b"] else c["b"]

    claims = {}
    w = direction("E1")
    claims["E1_steer_vs_prompt_exact"] = (
        "steering produces more exactly-checked replies than the optimized prompt"
        if w == "steer"
        else "the optimized prompt produces more exactly-checked replies than steering"
        if w == "P1"
        else "not distinguished (not equivalence)"
    )
    claims["E2_steer_beats_base"] = (
        "claimed"
        if direction("E2") == "steer"
        else ("reverse: base beats steering" if direction("E2") == "base" else "not claimed")
    )
    claims["E3_effect_from_direction"] = (
        "claimed"
        if direction("E3") == "steer"
        else ("reverse: random beats steering" if direction("E3") == "random" else "not claimed")
    )
    w4 = direction("E4")
    claims["E4_fact_retention"] = (
        "steering loses required facts compared with prompting"
        if w4 == "P1"
        else "steering keeps more required facts than prompting"
        if w4 == "steer"
        else "not distinguished (not equivalence)"
    )
    off = d.get("offtask") or {}
    probe = d.get("probe") or {}
    if off:
        claims["G_gate_locality"] = (
            "claimed" if off["identical_gated"] >= GATE_BAR * off["n"] / 40 else "not claimed"
        ) + f" ({off['identical_gated']}/{off['n']} identical; ungated {off['identical_ungated']}/{off['n']})"
    else:
        claims["G_gate_locality"] = "not testable (no off-task output)"
    fire = probe.get("test_fire_rate")
    claims["probe_fire_rate_note"] = (
        None
        if fire is None
        else "steer_cond reported separately: probe fired on fewer than 90% of test tickets"
        if fire < FIRE_BAR
        else f"probe fired on {probe['test_fired']}/{probe['test_n']} test tickets"
    )

    keys = ("exact_ok", "strings_ok", "no_wrong_values", "degenerate", "rubric_accepted", "apology")
    table = {
        k: {
            **{m: v[m] for m in keys},
            "exact_ok_ci95": v["exact_ok_ci95"],
            "words_mean": v["words_mean"],
            "words_median": v["words_median"],
            "within_40_words": v["within_40_words"],
            "seconds_per_item": v["seconds_per_item"],
        }
        for k, v in arms.items()
    }
    out = {
        "protocol": "CAMPAIGN_IV_PROTOCOL.md A10",
        "source": src.name,
        "smoke": d.get("smoke"),
        "confirmatory": conf,
        "claims": claims,
        "descriptive_table": table,
        "probe": probe,
        "offtask": {k: v for k, v in off.items() if k != "samples"},
        "construction": d.get("construction"),
        "weights_untouched": d.get("weights_untouched"),
    }
    dst.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    for t, c in conf.items():
        print(t, c["a"], "vs", c["b"], c["measure"], c.get("only_a"), c.get("only_b"), c["p_holm"], c["status"])
    print(json.dumps(claims, indent=1))


if __name__ == "__main__":
    main()
