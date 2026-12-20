"""Campaign IV WS2b analysis (amendment A2). Written before any full WS2b output existed.

python analyze_b.py RAW_B DATA_B OUT.json [--evidence DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402  (sets sys.path for evaluation)
from analyze import holm  # noqa: E402
from evaluation import mcnemar, wilson  # noqa: E402

VARIANTS = ("semantic", "opaque")
SEEDS = (0, 1, 2)
ALPHA = 0.05


def ok(arm: dict, variant: str) -> list[bool]:
    return [i["correct"] for i in sorted(arm["items"], key=lambda i: i["id"]) if i["split"] == variant]


def iut(arms: dict, other: str, variant: str) -> dict:
    per = {}
    for s in SEEDS:
        a, b = ok(arms[f"L+R-s{s}"], variant), ok(arms[other], variant)
        per[s] = mcnemar(a, b) | {"diff": (sum(a) - sum(b)) / len(a)}
    signs = {math.copysign(1, v["diff"]) if v["diff"] else 0 for v in per.values()}
    return {
        "comparison": f"L+R vs {other}, {variant} keys",
        "per_seed": per,
        "p_iut": max(v["p"] for v in per.values()),
        "lr_better_all_seeds": all(v["diff"] > 0 for v in per.values()),
        "same_sign_all_seeds": len(signs) == 1 and 0 not in signs,
    }


def sku_errors(arm: dict, d: dict, variant: str) -> dict:
    retr = run.Retriever({"catalogs": d["catalogs"]})
    items = {i["id"]: i for i in d["items"]}
    out = {
        "correct": 0,
        "product_name_in_code_field": 0,
        "other_retrieved_row": 0,
        "code_not_retrieved": 0,
        "missing_or_invalid": 0,
    }
    for it in arm["items"]:
        if it["split"] != variant:
            continue
        src = items[it["id"]]
        key = d["variants"][variant][src["business"]]["keys"]["sku"]
        got = json.loads(it["output"]).get(key) if it["output"] else None
        gold = src["values"]["sku"]
        top = [x.split(": ", 1)[1] for x in retr.top(src["business"], src["email"])]
        names = {c["product"].lower() for c in d["catalogs"][src["business"]]}
        if got == gold:
            out["correct"] += 1
        elif not isinstance(got, str):
            out["missing_or_invalid"] += 1
        elif got.lower() in names or got.lower().rstrip("s") in names:
            out["product_name_in_code_field"] += 1
        elif got in top:
            out["other_retrieved_row"] += 1
        else:
            out["code_not_retrieved"] += 1
    return out


def fields(arm: dict, d: dict, variant: str) -> dict:
    items = {i["id"]: i for i in d["items"]}
    acc: dict[str, list[bool]] = {r: [] for r in ("order", "sku", "quantity", "action")}
    for it in arm["items"]:
        if it["split"] != variant:
            continue
        src = items[it["id"]]
        keys = d["variants"][variant][src["business"]]["keys"]
        got = json.loads(it["output"]) if it["output"] else {}
        for r in acc:
            acc[r].append(got.get(keys[r]) == src["values"][r])
    return {r: sum(v) / len(v) for r, v in acc.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--evidence", type=Path)
    a = ap.parse_args()
    d = {p.stem: json.loads(p.read_text()) for p in a.data.glob("*.json") if p.stem != "manifest"}
    arms = {p.stem: json.loads(p.read_text()) for p in sorted(a.raw.glob("*.json"))}
    need = ["deterministic", "R", "R+I", *(f"L+R-s{s}" for s in SEEDS)]
    missing = [n for n in need if n not in arms]
    if missing:
        raise SystemExit(f"missing arms: {missing}")
    res: dict = {"protocol": "docs/research/CAMPAIGN_IV_PROTOCOL.md#a2", "arms": {}}
    retr = run.Retriever({"catalogs": d["catalogs"]})
    hits = [any(i["values"]["sku"] in x for x in retr.top(i["business"], i["email"])) for i in d["items"]]
    res["retrieval_recall_at_3"] = sum(hits) / len(hits)
    for name, arm in arms.items():
        r = {}
        for v in VARIANTS:
            o = ok(arm, v)
            r[v] = {
                "correct": sum(o),
                "n": len(o),
                "rate": sum(o) / len(o),
                "wilson95": wilson(sum(o), len(o)),
                "fields": fields(arm, d, v),
                "sku_errors": sku_errors(arm, d, v),
            }
        r["cost"], r["identity_digest"] = arm.get("cost"), arm.get("identity_digest")
        res["arms"][name] = r
    if a.evidence:
        res["codeproof"] = codeproof(arms, d, a.evidence)
    tests = {"G1": iut(arms, "R", "semantic"), "G2": iut(arms, "R", "opaque"), "G3": iut(arms, "R+I", "semantic")}
    for h, v in holm({h: t["p_iut"] for h, t in tests.items()}).items():
        tests[h] |= v
    res["tests"] = tests
    res["secondary"] = {f"R+I_vs_R_{v}": mcnemar(ok(arms["R+I"], v), ok(arms["R"], v)) for v in VARIANTS}
    g1, g2, g3 = (tests[h] for h in ("G1", "G2", "G3"))
    rep = lambda t: t["significant"] and t["lr_better_all_seeds"]  # noqa: E731
    if rep(g1) and rep(g2):
        claim = "gain replicates and does not depend on field names"
    elif rep(g1):
        claim = "gain may depend on field-name semantics"
    else:
        claim = "WS2 exploratory gain did not replicate (G1 not significant in favour of L+R)"
    res["interpretation"] = {
        "replication": claim,
        "vs_instruction_prompt": "adapter beat the fixed instruction prompt that was tried"
        if rep(g3)
        else "a fixed instruction prompt was not shown to be worse than the adapter",
    }
    a.out.write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print(json.dumps(res["interpretation"], indent=1))
    for h, t in tests.items():
        print(h, round(t["p_iut"], 6), t["p_holm"], t["significant"], t["lr_better_all_seeds"])
    for n, r in res["arms"].items():
        print(n, {v: f"{r[v]['correct']}/{r[v]['n']}" for v in VARIANTS})


def codeproof(arms: dict, d: dict, ev: Path) -> dict:
    from neuralsurgeon.personalize import codeproof as cp

    try:
        cp.binary()
    except FileNotFoundError:
        return {"status": "codeproof_unavailable"}
    ev.mkdir(parents=True, exist_ok=True)
    items = {i["id"]: i for i in d["items"]}
    out = {}
    for name, arm in arms.items():
        man = ev / f"{name}.manifest.json"
        man.write_text(
            run.canon(arm["identity"])
            if arm.get("identity")
            else run.canon({"arm": name, "code_digest": arm["code_digest"]})
        )
        out[name] = {}
        for v in VARIANTS:
            its = [i for i in arm["items"] if i["split"] == v]
            ds = cp.write_jsonl(
                ev / f"{name}.{v}.dataset.jsonl",
                [
                    {"id": i["id"], "input": items[i["id"]]["email"], "expected": items[i["id"]]["expected"][v]}
                    for i in its
                ],
            )
            pr = cp.write_jsonl(ev / f"{name}.{v}.pred.jsonl", [{"id": i["id"], "output": i["output"]} for i in its])
            rep = cp.eval_model(
                dataset=ds,
                predictions=pr,
                model=name,
                manifest=man,
                task=f"ws2b-{v}",
                out=ev / f"{name}.{v}.report.json",
                min_score=0.9,
                min_samples=30,
                scorer="json",
            )
            est = rep["checks"][0]["estimate"]
            py = sum(i["correct"] for i in its) / len(its)
            out[name][v] = {
                "value": est["value"],
                "matches_python": abs(est["value"] - py) < 1e-12,
                "subject_digest": rep["subject"]["digest"],
            }
    return out


if __name__ == "__main__":
    main()
