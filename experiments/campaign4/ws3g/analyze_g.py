"""Campaign IV WS3g analysis (protocol amendment A15).

    python analyze_g.py WS3G_RAW OUT_JSON [WS3G_DATA]

Primary (600 unambiguous items): floor verdicts (A12 tiers) for TA, E, H, HR, with O as the
model ceiling; exact McNemar TA/E/H/HR vs T and HR vs H, Holm over five; error decomposition
against O. Secondary: per-type and per-language accuracy, gold-row recall, alias-covered vs
uncovered terms, ambiguous committed-code rates, SKU-field errors, retrieval and generation cost.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws3e"))
sys.path.insert(0, str(HERE))
import analyze_e as ae  # noqa: E402
import retrieval_g as rg  # noqa: E402

ad = ae.ad
FLOOR, ALPHA = ad.FLOOR, ad.ALPHA
ALL = ("T", "TA", "E", "H", "HR", "O")
CANDIDATES = ("TA", "E", "H", "HR")
TESTS = {
    "TA_vs_T": ("TA", "T"),
    "E_vs_T": ("E", "T"),
    "H_vs_T": ("H", "T"),
    "HR_vs_T": ("HR", "T"),
    "HR_vs_H": ("HR", "H"),
}


def unamb(arm: dict) -> dict:
    return arm | {"items": [i for i in arm["items"] if i.get("ptype") != "ambiguous"]}


def acc(its: list[dict]) -> dict:
    k, n = sum(bool(i["correct"]) for i in its), len(its)
    return {"correct": k, "n": n, "accuracy": k / n if n else None, "wilson95": list(ad.wilson(k, n)) if n else None}


def committed(arm: dict, data: Path) -> dict:
    biz = json.loads((data / "businesses.json").read_text())
    cats = json.loads((data / "catalogs.json").read_text())
    out: dict = {}
    for it in arm["items"]:
        if it.get("ptype") != "ambiguous":
            continue
        key = biz[it["business"]]["keys"]["sku"]
        try:
            got = json.loads(it["output"]).get(key)
        except (json.JSONDecodeError, AttributeError, TypeError):
            got = None
        c = out.setdefault(it["kind"], {"committed": 0, "n": 0})
        c["committed"] += got in {x["sku"] for x in cats[it["business"]]}
        c["n"] += 1
    if out:
        out["all"] = {"committed": sum(v["committed"] for v in out.values()), "n": sum(v["n"] for v in out.values())}
    return out


def coverage(arm: dict, data: Path) -> dict:
    al = rg.aliases()
    cats = json.loads((data / "catalogs.json").read_text())
    biz = json.loads((data / "businesses.json").read_text())
    exp = {}
    for s in ("test_seen", "test_unseen_sku", "test_unseen_biz"):
        for r in json.loads((data / f"{s}.json").read_text()):
            exp[r["id"]] = r
    groups: dict = {}
    for it in arm["items"]:
        if it.get("ptype") not in ("en_syn", "el"):
            continue
        r = exp[it["id"]]
        gold = r["expected"][biz[r["business"]]["keys"]["sku"]]
        noun = rg.noun_of(next(c["product"] for c in cats[r["business"]] if c["sku"] == gold))
        lang = "en" if it["ptype"] == "en_syn" else "el"
        covered = rg.fold(r["term"]) in {rg.fold(a) for a in al[noun][lang]}
        groups.setdefault(f"{it['ptype']}:{'covered' if covered else 'uncovered'}", []).append(it)
    return {k: acc(v) for k, v in sorted(groups.items())}


def main() -> None:
    raw, dst = Path(sys.argv[1]), Path(sys.argv[2])
    data = Path(sys.argv[3]) if len(sys.argv) > 3 else raw.parent / "data"
    arms = {p.stem: json.loads(p.read_text()) for p in raw.glob("*.json")}
    missing = sorted(set(ALL) - set(arms))
    out: dict = {"protocol": "CAMPAIGN_IV_PROTOCOL.md A15", "missing_arms": missing, "arms": {}}
    for a, v in sorted(arms.items()):
        u = unamb(v)
        k, n = sum(ad.ok(u).values()), len(u["items"])
        types: dict = {}
        for key in sorted({str(i.get("ptype")) for i in u["items"]}):
            types[key] = acc([i for i in u["items"] if str(i.get("ptype")) == key])
        langs = {lg: acc([i for i in u["items"] if i.get("lang", "en") == lg]) for lg in ("en", "el")}
        rec_by: dict = {}
        for key in sorted({str(i.get("ptype")) for i in u["items"]}):
            its = [i for i in u["items"] if str(i.get("ptype")) == key]
            rec_by[key] = {"retrieved": sum(bool(i["gold_retrieved"]) for i in its), "n": len(its)}
        out["arms"][a] = {
            **ad.verdict(k, n),
            "per_type": types,
            "per_language": langs,
            "recall_at_3": rec_by,
            "by_retrieval": ae.conditional(u),
            "alias_coverage": coverage(v, data),
            "ambiguous_committed": committed(v, data),
            "sku_field": ad.sku_errors(u, data),
            "retrieval_s_per_query": v["cost"]["retrieval_s_per_query"],
            "per_query_s": v["cost"]["per_query_s"],
            "rss_after_setup_mb": v["cost"]["rss_after_setup_mb"],
            "peak_rss_mb": v["cost"]["peak_rss_mb"],
        }
    if missing:
        out["status"] = "incomplete: missing arms; no tests or decision computed"
        dst.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
        print(out["status"], missing)
        return
    ua = {a: unamb(v) for a, v in arms.items()}
    out["confirmatory"] = ae.holm_tests(ua, TESTS)
    out["floor_verdicts"] = {a: out["arms"][a]["verdict"] for a in CANDIDATES}
    o_ok = ad.ok(ua["O"])
    decomp = {}
    for a in ALL:
        a_ok = ad.ok(ua[a])
        decomp[a] = {
            "model_errors": sum(not o_ok[i] for i in o_ok),
            "retrieval_errors": sum(o_ok[i] and not a_ok[i] for i in o_ok),
            "right_only_in_arm": sum(a_ok[i] and not o_ok[i] for i in o_ok),
            "wrong_in_arm": sum(not a_ok[i] for i in a_ok),
        }
    out["decomposition_vs_oracle"] = decomp
    o = out["arms"]["O"]
    out["oracle_note"] = (
        "retrieval alone cannot bring this model to the 0.90 floor on these items"
        if o["accuracy"] < FLOOR
        else f"with perfect retrieval the model reaches {o['accuracy']:.3f} ({o['verdict']})"
    )
    cands = [a for a in CANDIDATES if out["arms"][a]["accuracy"] >= FLOOR]
    out["outcome"] = (
        f"candidate retriever(s) reported to the owner: {cands}"
        if cands
        else "no tested retriever reaches the 0.90 floor"
    ) + "; the configuration of record is not changed by an agent; no fine-tuning follows from this study"
    out["status"] = "complete"
    dst.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    for a in ALL:
        v = out["arms"][a]
        pt = {t: f"{x['correct']}/{x['n']}" for t, x in v["per_type"].items()}
        print(
            a,
            v["correct"],
            "/",
            v["n"],
            round(v["accuracy"], 4),
            [round(x, 4) for x in v["wilson95"]],
            v["verdict"],
            pt,
        )
    for t, c in out["confirmatory"].items():
        print(t, c["correct_a"], "vs", c["correct_b"], c["only_a"], c["only_b"], f"{c['p_holm']:.3g}", c["result"])
    print("decomposition:", decomp)
    print("oracle:", out["oracle_note"])
    print("outcome:", out["outcome"])


if __name__ == "__main__":
    main()
