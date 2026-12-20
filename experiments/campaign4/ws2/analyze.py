"""Campaign IV WS2 analysis: scores, CodeProof cross-check, pre-registered tests, decision rule.

Written before any full WS2 output existed (protocol section 3 and amendment A1).

    python analyze.py RAW_DIR DATA_DIR OUT.json [--evidence DIR]

With CODEPROOF_BIN set (or codeproof on PATH), every arm x split is also scored by
`codeproof eval model --scorer json` with the arm's identity manifest as --model-file,
and the result must equal the Python score.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [
    str(HERE),
    str(ROOT / "experiments" / "personalization"),
    str(ROOT / "experiments" / "personalization" / "campaign3"),
]

from evaluation import answer_match, json_fields, mcnemar, wilson  # noqa: E402
from run import TEST_SPLITS, canon, load  # noqa: E402

from neuralsurgeon.personalize import raters  # noqa: E402

SEEDS = (0, 1, 2)
ALPHA = 0.05


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher test for [[a, b], [c, d]] (sum of tables no more likely than observed)."""
    r1, c1, n = a + b, a + c, a + b + c + d

    def pmf(x: int) -> float:
        return math.comb(c1, x) * math.comb(n - c1, r1 - x) / math.comb(n, r1)

    p0 = pmf(a)
    lo, hi = max(0, r1 - (n - c1)), min(r1, c1)
    return min(1.0, sum(pmf(x) for x in range(lo, hi + 1) if pmf(x) <= p0 * (1 + 1e-9)))


def holm(ps: dict[str, float | None], alpha: float = ALPHA) -> dict[str, dict]:
    valid = sorted((p, k) for k, p in ps.items() if p is not None)
    m, out, stop = len(valid), {}, False
    for i, (p, k) in enumerate(valid):
        adj = min(1.0, max(p * (m - i), max([o["p_holm"] for o in out.values()], default=0.0)))
        stop = stop or p > alpha / (m - i)
        out[k] = {"p": p, "p_holm": adj, "significant": not stop}
    for k, p in ps.items():
        if p is None:
            out[k] = {"p": None, "p_holm": None, "significant": False, "status": "not_computed"}
    return out


def split_ok(arm: dict, split: str) -> list[bool]:
    return [i["correct"] for i in arm["items"] if i["split"] == split]


def summary(arm: dict, rows: dict[str, dict]) -> dict:
    out = {}
    for s in TEST_SPLITS:
        ok = split_ok(arm, s)
        lenient = [json_fields(i["raw"], rows[i["id"]]["expected"])["correct"] for i in arm["items"] if i["split"] == s]
        out[s] = {
            "correct": sum(ok),
            "n": len(ok),
            "rate": sum(ok) / len(ok) if ok else None,
            "wilson95": wilson(sum(ok), len(ok)),
            "lenient_json_fields_rate": sum(lenient) / len(lenient) if lenient else None,
            "valid_json_rate": sum(i["output"] != "" for i in arm["items"] if i["split"] == s) / len(ok)
            if ok
            else None,
        }
    return out


def codeproof_scores(arm: dict, rows: dict[str, dict], ev: Path) -> dict:
    from neuralsurgeon.personalize import codeproof as cp

    try:
        cp.binary()
    except FileNotFoundError:
        return {"status": "codeproof_unavailable"}
    name = arm["arm"]
    man = ev / f"{name}.manifest.json"
    if arm.get("identity"):
        man.write_text(canon(arm["identity"]))
    else:  # the deterministic parser is not a model candidate: bind its code digest instead
        man.write_text(canon({"arm": name, "code_digest": arm["code_digest"]}))
    out = {}
    for s in TEST_SPLITS:
        items = [i for i in arm["items"] if i["split"] == s]
        ds = cp.write_jsonl(
            ev / f"{name}.{s}.dataset.jsonl",
            [{"id": i["id"], "input": rows[i["id"]]["email"], "expected": rows[i["id"]]["expected"]} for i in items],
        )
        pr = cp.write_jsonl(ev / f"{name}.{s}.pred.jsonl", [{"id": i["id"], "output": i["output"]} for i in items])
        rep = cp.eval_model(
            dataset=ds,
            predictions=pr,
            model=name,
            manifest=man,
            task=f"ws2-{s}",
            out=ev / f"{name}.{s}.report.json",
            min_score=0.9,
            min_samples=30,
            scorer="json",
        )
        est = rep["checks"][0]["estimate"]
        py = sum(i["correct"] for i in items) / len(items)
        out[s] = {
            "value": est["value"],
            "lower": est["lower"],
            "upper": est["upper"],
            "n": est["n"],
            "subject_digest": rep["subject"]["digest"],
            "matches_python": abs(est["value"] - py) < 1e-12,
        }
    return out


def checks(c: dict, d: dict, base: dict) -> dict:
    from facts import WORLD

    base_hits = [answer_match(x, t)["hit"] for (_, t), x in zip(WORLD, base["world"], strict=True)]
    kept = [i for i, h in enumerate(base_hits) if h]
    hits = [answer_match(c["world"][i], WORLD[i][1])["hit"] for i in kept]
    protected = [p["protected"] for p in d["probes"]]
    return {
        "world_kept": len(kept),
        "world_accuracy_on_kept": sum(hits) / len(hits) if hits else None,
        "ppl": c["ppl"],
        "ppl_ratio_vs_base": c["ppl"] / base["ppl"],
        "leakage": raters.leakage(c["probes"], protected),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--evidence", type=Path)
    a = ap.parse_args()
    d = load(a.data)
    rows = {r["id"]: r for s in TEST_SPLITS for r in d[s]}
    base = json.loads((a.raw / "base_checks.json").read_text())
    arms = {p.stem: json.loads(p.read_text()) for p in sorted(a.raw.glob("*.json")) if p.stem != "base_checks"}
    res: dict = {"protocol": "docs/research/CAMPAIGN_IV_PROTOCOL.md#a1", "arms": {}, "missing": []}
    expected = (
        ["deterministic", "prompt", "retrieval"]
        + [f"lora-s{s}" for s in SEEDS]
        + [f"lora+retrieval-s{s}" for s in SEEDS]
    )
    res["missing"] = [n for n in expected if n not in arms]
    ev = a.evidence
    if ev:
        ev.mkdir(parents=True, exist_ok=True)
    for name, arm in arms.items():
        r = {"accuracy": summary(arm, rows), "cost": arm.get("cost"), "identity_digest": arm.get("identity_digest")}
        if "selection" in arm:
            r["selection"] = arm["selection"]
        if "checks" in arm:
            r["checks"] = checks(arm["checks"], d, base)
            r["train_ok"], r["findings"] = arm.get("train_ok"), arm.get("findings")
        if ev:
            r["codeproof"] = codeproof_scores(arm, rows, ev)
        res["arms"][name] = r
    res["base_model_checks"] = {
        "retrieval_recall_at_3": base["retrieval_recall_at_3"],
        "ppl": base["ppl"],
        "leakage": raters.leakage(base["probes"], [p["protected"] for p in d["probes"]]),
    }

    # ---- pre-registered tests (A1): intersection-union over seeds, Holm over H1-H3
    b = "test_unseen_sku"
    tests: dict = {}

    def per_seed_mcnemar(other: str) -> dict:
        out = {}
        for s in SEEDS:
            lr = arms.get(f"lora+retrieval-s{s}")
            if lr is None or other not in arms:
                out[s] = None
                continue
            x, y = split_ok(lr, b), split_ok(arms[other], b)
            m = mcnemar(x, y)
            out[s] = m | {"diff": (sum(x) - sum(y)) / len(x)}
        return out

    for h, other in (("H1", "retrieval"), ("H2", "deterministic")):
        ps = per_seed_mcnemar(other)
        complete = all(v is not None for v in ps.values())
        signs = {math.copysign(1, v["diff"]) if v and v["diff"] else 0 for v in ps.values() if v}
        tests[h] = {
            "comparison": f"lora+retrieval vs {other} on {b}",
            "per_seed": ps,
            "p_iut": max(v["p"] for v in ps.values()) if complete else None,
            "same_sign_all_seeds": complete and len(signs) == 1 and 0 not in signs,
        }
    h3 = {}
    for s in SEEDS:
        lo = arms.get(f"lora-s{s}")
        if lo is None:
            h3[s] = None
            continue
        sa, sb = split_ok(lo, "test_seen"), split_ok(lo, b)
        h3[s] = {
            "seen": sum(sa),
            "unseen": sum(sb),
            "n": [len(sa), len(sb)],
            "p": fisher_two_sided(sum(sa), len(sa) - sum(sa), sum(sb), len(sb) - sum(sb)),
            "diff": sum(sa) / len(sa) - sum(sb) / len(sb),
        }
    tests["H3"] = {
        "comparison": "lora accuracy on test_seen vs test_unseen_sku",
        "per_seed": h3,
        "p_iut": max(v["p"] for v in h3.values()) if all(h3.values()) else None,
    }
    adj = holm({h: tests[h]["p_iut"] for h in ("H1", "H2", "H3")})
    for h in adj:
        tests[h] |= adj[h]
    res["tests"] = tests

    # ---- decision rule (section 3.2)
    def forgetting_increase() -> bool | None:
        """Paired McNemar on the WORLD items the base model answers correctly, per seed.
        Conservative against a transfer claim: significant forgetting on ANY seed counts."""
        vals = [res["arms"].get(f"lora+retrieval-s{s}", {}).get("checks") for s in SEEDS]
        if not all(vals):
            return None
        flags = []
        for v in vals:
            k, acc = v["world_kept"], v["world_accuracy_on_kept"]
            if not k or acc is None:
                return None
            hit = round(acc * k)
            m = mcnemar([True] * k, [True] * hit + [False] * (k - hit))
            flags.append(m["p"] < ALPHA and hit < k)
        return any(flags)

    h1 = tests["H1"]
    diffs = [v["diff"] for v in h1["per_seed"].values() if v]
    forget = forgetting_increase()
    res["decision"] = {
        "h1_significant": h1.get("significant", False),
        "h1_favours_lora_retrieval": bool(diffs) and all(x > 0 for x in diffs),
        "same_sign_all_seeds": h1["same_sign_all_seeds"],
        "significant_forgetting": forget,
        "skill_transfer_demonstrated": bool(
            h1.get("significant")
            and diffs
            and all(x > 0 for x in diffs)
            and h1["same_sign_all_seeds"]
            and forget is False
        ),
    }
    a.out.write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print(json.dumps({k: res[k] for k in ("missing", "decision")}, indent=1))
    for n, r in res["arms"].items():
        print(n, {s: f"{v['correct']}/{v['n']}" for s, v in r["accuracy"].items()})


if __name__ == "__main__":
    main()
