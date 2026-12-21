"""Campaign IV WS3d analysis (protocol amendment A12).

    python analyze_d.py WS3D_RAW OUT_JSON

K1: three-tier verdict for the configuration of record against the 0.90 floor (Wilson 95%).
K2, K3: exact McNemar, Holm over two. Secondary: the A11 rule re-applied at 0.90, per-split
accuracy, seeds 1 and 2, SKU-field error types, cost.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "personalization" / "campaign3"))
from evaluation import mcnemar, wilson  # noqa: E402

FLOOR, TIE, ALPHA = 0.90, 0.15, 0.05
RECORD = "L-LR-bf16-s0"
REFERENCE = "L-R-bf16"
CANDIDATES = ["S-LR-bf16-s0", "L-LR-bf16-s0"]
TESTS = {"K2": (RECORD, "L-R-bf16"), "K3": (RECORD, "S-LR-bf16-s0")}


def holm(ps: dict[str, float]) -> dict[str, float]:
    order = sorted(ps, key=ps.get)
    m, out, run = len(order), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def ok(arm: dict) -> dict[str, bool]:
    return {i["id"]: bool(i["correct"]) for i in arm["items"]}


def paired(a: dict, b: dict) -> dict:
    ra, rb = ok(a), ok(b)
    ids = sorted(ra)
    if ids != sorted(rb):
        raise SystemExit("arms are not paired on the same items")
    x, y = [ra[i] for i in ids], [rb[i] for i in ids]
    m = mcnemar(x, y)
    return {
        "n": len(ids),
        "correct_a": sum(x),
        "correct_b": sum(y),
        "only_a": m["only_a"],
        "only_b": m["only_b"],
        "p": m["p"],
    }


def verdict(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    acc = k / n
    if lo >= FLOOR:
        v = "meets the 0.90 floor on fresh items (confirmed)"
    elif acc >= FLOOR:
        v = "consistent with the 0.90 floor, not confirmed"
    else:
        v = "below the 0.90 floor on fresh items"
    return {"correct": k, "n": n, "accuracy": acc, "wilson95": [lo, hi], "verdict": v}


def sku_errors(arm: dict, data: Path) -> dict:
    biz = json.loads((data / "businesses.json").read_text())
    cats = json.loads((data / "catalogs.json").read_text())
    exp = {}
    for split in ("test_seen", "test_unseen_sku", "test_unseen_biz"):
        for r in json.loads((data / f"{split}.json").read_text()):
            exp[r["id"]] = r
    counts = {"correct": 0, "name_in_code": 0, "other_catalog_code": 0, "not_a_code": 0, "missing_or_invalid": 0}
    for it in arm["items"]:
        r = exp[it["id"]]
        key = biz[r["business"]]["keys"]["sku"]
        try:
            got = json.loads(it["output"]).get(key)
        except (json.JSONDecodeError, AttributeError, TypeError):
            got = None
        codes = {c["sku"] for c in cats[r["business"]]}
        names = {c["product"].lower() for c in cats[r["business"]]}
        if got == r["expected"][key]:
            counts["correct"] += 1
        elif not isinstance(got, str):
            counts["missing_or_invalid"] += 1
        elif got.lower() in names or any(n in got.lower() for n in names):
            counts["name_in_code"] += 1
        elif got in codes:
            counts["other_catalog_code"] += 1
        else:
            counts["not_a_code"] += 1
    return counts


def main() -> None:
    raw, dst = Path(sys.argv[1]), Path(sys.argv[2])
    data = Path(sys.argv[3]) if len(sys.argv) > 3 else raw.parent / "data"
    arms = {p.stem: json.loads(p.read_text()) for p in raw.glob("*.json")}
    needed = {RECORD, REFERENCE, *CANDIDATES}
    missing = sorted(needed - set(arms))
    out: dict = {"protocol": "CAMPAIGN_IV_PROTOCOL.md A12", "missing_arms": missing}
    out["arms"] = {}
    for a, v in sorted(arms.items()):
        k, n = sum(ok(v).values()), len(v["items"])
        splits = {}
        for s in ("test_seen", "test_unseen_sku", "test_unseen_biz"):
            its = [i for i in v["items"] if i["split"] == s]
            splits[s] = {"correct": sum(i["correct"] for i in its), "n": len(its)}
        out["arms"][a] = {
            **verdict(k, n),
            "per_split": splits,
            "per_query_s": v["cost"]["per_query_s"],
            "rss_after_setup_mb": v["cost"]["rss_after_setup_mb"],
            "peak_rss_mb": v["cost"]["peak_rss_mb"],
            "weight_bytes": v["cost"]["weight_bytes"],
            "sku_field": sku_errors(v, data),
        }
    if missing:
        out["status"] = "incomplete: missing arms; no tests or decision computed"
        dst.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
        print(out["status"], missing)
        return
    out["K1"] = out["arms"][RECORD] | {"arm": RECORD}
    conf = {t: paired(arms[a], arms[b]) | {"a": a, "b": b} for t, (a, b) in TESTS.items()}
    ph = holm({t: c["p"] for t, c in conf.items()})
    for t, c in conf.items():
        c["p_holm"] = ph[t]
        c["significant"] = ph[t] < ALPHA
        c["result"] = (
            f"{c['a'] if c['only_a'] > c['only_b'] else c['b']} more accurate"
            if c["significant"]
            else "not distinguished (not equivalence)"
        )
    out["confirmatory"] = conf
    # A11 rule re-applied at the owner's floor
    tests = {a: paired(arms[a], arms[REFERENCE]) for a in CANDIDATES}
    pt = holm({a: t["p"] for a, t in tests.items()})
    acceptable = []
    for a in CANDIDATES:
        worse = pt[a] < ALPHA and tests[a]["only_b"] > tests[a]["only_a"]
        tests[a] |= {"p_holm": pt[a], "significantly_worse": worse}
        if out["arms"][a]["accuracy"] >= FLOOR and not worse:
            acceptable.append(a)
    rec = None
    if acceptable:
        fastest = min(arms[a]["cost"]["per_query_s"] for a in acceptable)
        tied = [a for a in acceptable if arms[a]["cost"]["per_query_s"] <= fastest * (1 + TIE)]
        rec = min(tied, key=lambda a: arms[a]["cost"]["rss_after_setup_mb"])
    out["decision_recheck"] = {
        "floor": FLOOR,
        "reference": REFERENCE,
        "tests": tests,
        "acceptable": acceptable,
        "recommended": rec,
        "note": None if acceptable else "no tested configuration meets the owner's floor on fresh items",
    }
    out["seeds"] = {a: out["arms"][a]["verdict"] for a in ("L-LR-bf16-s1", "L-LR-bf16-s2") if a in arms}
    out["status"] = "complete"
    dst.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    k1 = out["K1"]
    print(
        "K1",
        k1["correct"],
        "/",
        k1["n"],
        round(k1["accuracy"], 4),
        [round(x, 4) for x in k1["wilson95"]],
        k1["verdict"],
    )
    for t, c in conf.items():
        print(
            t, c["a"], c["correct_a"], "vs", c["b"], c["correct_b"], c["only_a"], c["only_b"], c["p_holm"], c["result"]
        )
    print("decision re-check:", rec, acceptable)


if __name__ == "__main__":
    main()
