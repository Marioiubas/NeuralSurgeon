"""Campaign IV WS3e analysis (protocol amendment A13).

    python analyze_e.py WS3E_RAW OUT_JSON [WS3E_DATA]

F1 (RN vs RC), F2 (R8 vs RC): exact McNemar, Holm over two. Floor verdicts (A12's three tiers)
for RN and R8, each reported, none selected. Secondary: RC against the floor, RN vs R8
(uncorrected), gold-row recall per retriever and split (no model), accuracy conditional on
retrieval, SKU-field errors, cost, and the A11 rule at 0.90 with reference PN.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws3d"))
sys.path.insert(0, str(HERE))
import analyze_d as ad  # noqa: E402  (also puts campaign3's evaluation on the path)

FLOOR, TIE, ALPHA = ad.FLOOR, ad.TIE, ad.ALPHA
CONTROL = "RC"
FIXED = ["RN", "R8"]
REFERENCE = "PN"
TESTS = {"F1": ("RN", "RC"), "F2": ("R8", "RC")}
SPLITS = ("test_seen", "test_unseen_sku", "test_unseen_biz")


def recall(data: Path) -> dict:
    import eff_e

    d = eff_e.ws2.load(data)
    out = {}
    for name in eff_e.RETRIEVERS:
        r = eff_e.Retriever(d, name)
        per = {}
        for s in SPLITS:
            hit = 0
            for row in d[s]:
                gold = row["expected"][d["businesses"][row["business"]]["keys"]["sku"]]
                hit += any(x.endswith(": " + gold) for x in r.top(row["business"], row["email"]))
            per[s] = {"retrieved": hit, "n": len(d[s])}
        tot = sum(v["retrieved"] for v in per.values())
        out[name] = {"per_split": per, "retrieved": tot, "n": sum(v["n"] for v in per.values())}
    return out


def conditional(arm: dict) -> dict:
    res = {}
    for flag in (True, False):
        its = [i for i in arm["items"] if i["gold_retrieved"] is flag]
        res["retrieved" if flag else "not_retrieved"] = {"correct": sum(i["correct"] for i in its), "n": len(its)}
    return res


def holm_tests(arms: dict, tests: dict) -> dict:
    conf = {t: ad.paired(arms[a], arms[b]) | {"a": a, "b": b} for t, (a, b) in tests.items()}
    ph = ad.holm({t: c["p"] for t, c in conf.items()})
    for t, c in conf.items():
        c["p_holm"] = ph[t]
        c["significant"] = ph[t] < ALPHA
        c["result"] = (
            f"{c['a'] if c['only_a'] > c['only_b'] else c['b']} more accurate"
            if c["significant"]
            else "not distinguished (not equivalence)"
        )
    return conf


def main() -> None:
    raw, dst = Path(sys.argv[1]), Path(sys.argv[2])
    data = Path(sys.argv[3]) if len(sys.argv) > 3 else raw.parent / "data"
    arms = {p.stem: json.loads(p.read_text()) for p in raw.glob("*.json")}
    missing = sorted({CONTROL, REFERENCE, *FIXED} - set(arms))
    out: dict = {"protocol": "CAMPAIGN_IV_PROTOCOL.md A13", "missing_arms": missing, "arms": {}}
    out["recall"] = recall(data)
    for a, v in sorted(arms.items()):
        k, n = sum(ad.ok(v).values()), len(v["items"])
        splits = {}
        for s in SPLITS:
            its = [i for i in v["items"] if i["split"] == s]
            splits[s] = {"correct": sum(i["correct"] for i in its), "n": len(its)}
        out["arms"][a] = {
            **ad.verdict(k, n),
            "retriever": v["retriever"],
            "per_split": splits,
            "by_retrieval": conditional(v),
            "per_query_s": v["cost"]["per_query_s"],
            "rss_after_setup_mb": v["cost"]["rss_after_setup_mb"],
            "peak_rss_mb": v["cost"]["peak_rss_mb"],
            "weight_bytes": v["cost"]["weight_bytes"],
            "sku_field": ad.sku_errors(v, data),
        }
    if missing:
        out["status"] = "incomplete: missing arms; no tests or decision computed"
        dst.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
        print(out["status"], missing)
        return
    out["confirmatory"] = holm_tests(arms, TESTS)
    out["floor_verdicts"] = {a: out["arms"][a]["verdict"] for a in FIXED}
    candidates = [a for a in FIXED if out["arms"][a]["accuracy"] >= FLOOR]
    out["outcome"] = (
        f"reported to the owner as candidate change(s) to the configuration of record: {candidates}; "
        "the configuration of record is not changed by an agent"
        if candidates
        else "neither retrieval fix brings the configuration of record to the 0.90 floor; reported to the owner"
    )
    sec = {"RC_floor": out["arms"][CONTROL]["verdict"], "RN_vs_R8": ad.paired(arms["RN"], arms["R8"])}
    sec["RN_vs_R8"] |= {"a": "RN", "b": "R8", "note": "uncorrected"}
    tests = {a: ad.paired(arms[a], arms[REFERENCE]) for a in FIXED}
    pt = ad.holm({a: t["p"] for a, t in tests.items()})
    acceptable = []
    for a in FIXED:
        worse = pt[a] < ALPHA and tests[a]["only_b"] > tests[a]["only_a"]
        tests[a] |= {"p_holm": pt[a], "significantly_worse": worse}
        if out["arms"][a]["accuracy"] >= FLOOR and not worse:
            acceptable.append(a)
    rec = None
    if acceptable:
        fastest = min(arms[a]["cost"]["per_query_s"] for a in acceptable)
        tied = [a for a in acceptable if arms[a]["cost"]["per_query_s"] <= fastest * (1 + TIE)]
        rec = min(tied, key=lambda a: arms[a]["cost"]["rss_after_setup_mb"])
    sec["decision"] = {
        "floor": FLOOR,
        "reference": REFERENCE,
        "tests": tests,
        "acceptable": acceptable,
        "recommended": rec,
        "note": None if acceptable else "no tested configuration meets the owner's floor on these items",
    }
    out["secondary"] = sec
    out["status"] = "complete"
    dst.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    for a in sorted(out["arms"]):
        v = out["arms"][a]
        print(a, v["correct"], "/", v["n"], round(v["accuracy"], 4), [round(x, 4) for x in v["wilson95"]], v["verdict"])
    for t, c in out["confirmatory"].items():
        print(
            t, c["a"], c["correct_a"], "vs", c["b"], c["correct_b"], c["only_a"], c["only_b"], c["p_holm"], c["result"]
        )
    print("recall:", {k: v["retrieved"] for k, v in out["recall"].items()})
    print("outcome:", out["outcome"])
    print("decision:", rec, acceptable)


if __name__ == "__main__":
    main()
