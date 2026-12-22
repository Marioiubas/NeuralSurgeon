"""Campaign IV WS3f analysis (protocol amendment A14).

    python analyze_f.py WS3F_RAW OUT_JSON [WS3F_DATA]

G1: A12 three-tier floor verdict for RN. G2 (RN vs RC), G3 (RG vs RN): exact McNemar, Holm over
two. Secondary: per-type accuracy with Wilson intervals, verdicts for R8/RG/PN, RN vs PN
(uncorrected), gold-row recall per retriever and type (no model), accuracy by retrieval,
SKU-field errors, cost, and the A11 rule at 0.90 with reference PN (Holm over three).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws3e"))
sys.path.insert(0, str(HERE))
import analyze_e as ae  # noqa: E402
import eff_f  # noqa: E402

ad = ae.ad
FLOOR, TIE, ALPHA = ad.FLOOR, ad.TIE, ad.ALPHA
CANDIDATE, CONTROL, TRI, REFERENCE = "RN", "RC", "RG", "PN"
ALL = ("RC", "RN", "R8", "RG", "PN")
TESTS = {"G2": ("RN", "RC"), "G3": ("RG", "RN")}
SPLITS = ("test_seen", "test_unseen_sku", "test_unseen_biz")


def recall(data: Path) -> dict:
    d = eff_f.ws2.load(data)
    out = {}
    for name in eff_f.RETRIEVER_NAMES:
        r = eff_f.make_retriever(d, name)
        per: dict = {}
        for s in SPLITS:
            for row in d[s]:
                gold = row["expected"][d["businesses"][row["business"]]["keys"]["sku"]]
                t = row.get("ptype")
                c = per.setdefault(str(t), {"retrieved": 0, "n": 0})
                c["retrieved"] += any(x.endswith(": " + gold) for x in r.top(row["business"], row["email"]))
                c["n"] += 1
        out[name] = {
            "per_type": per,
            "retrieved": sum(v["retrieved"] for v in per.values()),
            "n": sum(v["n"] for v in per.values()),
        }
    return out


def per_type(arm: dict) -> dict:
    out = {}
    for t in sorted({str(i["ptype"]) for i in arm["items"]}):
        its = [i for i in arm["items"] if str(i["ptype"]) == t]
        k, n = sum(i["correct"] for i in its), len(its)
        out[t] = {"correct": k, "n": n, "accuracy": k / n, "wilson95": list(ad.wilson(k, n))}
    return out


def main() -> None:
    raw, dst = Path(sys.argv[1]), Path(sys.argv[2])
    data = Path(sys.argv[3]) if len(sys.argv) > 3 else raw.parent / "data"
    arms = {p.stem: json.loads(p.read_text()) for p in raw.glob("*.json")}
    missing = sorted(set(ALL) - set(arms))
    out: dict = {"protocol": "CAMPAIGN_IV_PROTOCOL.md A14", "missing_arms": missing, "arms": {}}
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
            "per_type": per_type(v),
            "per_split": splits,
            "by_retrieval": ae.conditional(v),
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
    g1 = out["arms"][CANDIDATE]
    out["G1"] = {"arm": CANDIDATE, **{k: g1[k] for k in ("correct", "n", "accuracy", "wilson95", "verdict")}}
    conf = ae.holm_tests(arms, TESTS)
    out["confirmatory"] = conf
    failing = [t for t, v in g1["per_type"].items() if v["accuracy"] < FLOOR]
    if g1["accuracy"] >= FLOOR:
        outcome = f"RN holds on messier synthetic text ({g1['verdict']})"
    else:
        outcome = f"RN is below the 0.90 floor on messier synthetic text; types below 0.90: {failing}"
    rg = out["arms"][TRI]
    if conf["G3"]["significant"] and conf["G3"]["only_a"] > conf["G3"]["only_b"] and rg["accuracy"] >= FLOOR:
        outcome += f"; RG is an alternative candidate ({rg['verdict']})"
    out["outcome"] = outcome + "; the configuration of record is not changed by an agent"
    sec: dict = {"verdicts": {a: out["arms"][a]["verdict"] for a in ("R8", "RG", "PN", "RC")}}
    sec["RN_vs_PN"] = ad.paired(arms["RN"], arms["PN"]) | {"a": "RN", "b": "PN", "note": "uncorrected"}
    cands = ["RN", "R8", "RG"]
    tests = {a: ad.paired(arms[a], arms[REFERENCE]) for a in cands}
    pt = ad.holm({a: t["p"] for a, t in tests.items()})
    acceptable = []
    for a in cands:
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
    for a in ALL:
        v = out["arms"][a]
        pt_s = {t: f"{x['correct']}/{x['n']}" for t, x in v["per_type"].items()}
        print(
            a,
            v["correct"],
            "/",
            v["n"],
            round(v["accuracy"], 4),
            [round(x, 4) for x in v["wilson95"]],
            v["verdict"],
            pt_s,
        )
    for t, c in conf.items():
        print(
            t, c["a"], c["correct_a"], "vs", c["b"], c["correct_b"], c["only_a"], c["only_b"], c["p_holm"], c["result"]
        )
    print("recall:", {k: v["retrieved"] for k, v in out["recall"].items()})
    print("outcome:", out["outcome"])
    print("decision:", rec, acceptable)


if __name__ == "__main__":
    main()
