"""Campaign IV WS3k analysis (amendment A20).

    python analyze_k.py RAW OUT_JSON DATA

Primary, on S2: the working criterion (asks on >= 0.90 of unclear and <= 0.10 of clear items) and
right decisions vs S and N (exact McNemar, Holm over two). Everything else is secondary.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ws3h"))
import analyze_h as ah  # noqa: E402
import rules_k as rk  # noqa: E402

ad, ae, gates, rate = ah.ad, ah.ae, ah.gates, ah.rate
ws2 = gates.rg.ws2
ARMS = ("N", "S", "S2", "S2V", "S2-neg", "S2-fam", "K")
NEW_KINDS = ("two_noun", "negated_only")
LISTED = ("noun_only", "family_only", "two_family", "two_noun")


def main() -> None:
    raw, dst, data = (Path(x) for x in sys.argv[1:4])
    d = ws2.load(data)
    rows = ws2.test_rows(d)
    if "clear" not in rows[0]:  # smoke on WS2 items: all are clear
        rows = [r | {"clear": True, "ptype": "smoke", "lang": "en", "candidates": None} for r in rows]
    items = json.loads((raw / "N.json").read_text())["items"]
    assert [i["id"] for i in items] == [r["id"] for r in rows]
    n, sl = range(len(rows)), gates.Slots(d)
    biz = [r["business"] for r in rows]
    key = [d["businesses"][b]["keys"]["sku"] for b in biz]
    skus = {b: {c["sku"] for c in cat} for b, cat in d["catalogs"].items()}
    gold = [r["expected"][k] for r, k in zip(rows, key, strict=True)]
    model = [gates.emitted_code(i["output"], k) for i, k in zip(items, key, strict=True)]
    s2 = [rk.slots(sl, r["business"], r["email"]) for r in rows]
    neg = [rk.slots(sl, r["business"], r["email"], negation=False) for r in rows]
    fam = [rk.slots(sl, r["business"], r["email"], old_family=True) for r in rows]
    rule = {
        "N": [False for _ in n],
        "S": [sl.asks(sl.sims(r["business"], r["email"]), *rk.TAU_S) for r in rows],
        "S2": [rk.asks(s) for s in s2],
        "S2-neg": [rk.asks(s) for s in neg],
        "S2-fam": [rk.asks(s) for s in fam],
    }
    rule["S2V"] = [a or c not in skus[b] for a, c, b in zip(rule["S2"], model, biz, strict=True)]
    looked = [rk.lookup(sl, b, s) for b, s in zip(biz, s2, strict=True)]
    # The code each arm commits to; None means it asks.
    code = {a: [None if x else c for x, c in zip(v, model, strict=True)] for a, v in rule.items()} | {"K": looked}

    def exact(a: str, i: int) -> bool:
        """All four fields right; an asked item is not correct. K replaces only the code field."""
        if not rows[i]["clear"] or code[a][i] is None:
            return False
        if a != "K":
            return bool(items[i]["correct"])
        try:
            got = json.loads(items[i]["output"])
        except json.JSONDecodeError:
            return False
        return isinstance(got, dict) and got | {key[i]: looked[i]} == rows[i]["expected"]

    asked = {a: [code[a][i] is None for i in n] for a in ARMS}
    right = {a: [code[a][i] == gold[i] for i in n] for a in ARMS}  # gold is None on unclear items
    clear = [i for i in n if rows[i]["clear"]]
    unclear = [i for i in n if not rows[i]["clear"]]
    groups: dict = {}
    for i in n:
        groups.setdefault(f"{rows[i]['ptype']}:{rows[i]['lang']}", []).append(i)
    out: dict = {"protocol": "CAMPAIGN_IV_PROTOCOL.md A20", "tau_n": rk.TAU_N, "arms": {}}
    for a in ARMS:
        ex = [exact(a, i) for i in n]
        ac = rate([asked[a][i] for i in clear])
        au = rate([asked[a][i] for i in unclear]) if unclear else None
        lang = {lg: [i for i in clear if rows[i]["lang"] == lg] for lg in ("en", "el")}
        out["arms"][a] = {
            "right_decision": rate(right[a]),
            "clear": {
                "right_code": rate([right[a][i] for i in clear]),
                "silent_wrong_code": rate([not asked[a][i] and not right[a][i] for i in clear]),
                "asked": ac,
                "exact_match_asked_counts_as_wrong": ad.verdict(sum(ex[i] for i in clear), len(clear)),
                "exact_match_by_language": {lg: rate([ex[i] for i in v]) for lg, v in lang.items() if v},
            },
            "unclear": None
            if au is None
            else {
                "asked": au,
                "new_kinds": rate([asked[a][i] for i in unclear if rows[i]["ptype"] in NEW_KINDS]),
                "earlier_kinds": rate([asked[a][i] for i in unclear if rows[i]["ptype"] not in NEW_KINDS]),
            },
            "criterion": None if au is None else ah.criterion(au, ac),
            "silent_wrong_per_100_requests": 100 * sum(not asked[a][i] and not right[a][i] for i in n) / len(rows),
            "by_type": {
                k: {"n": len(v), "right_decision": sum(right[a][i] for i in v), "asked": sum(asked[a][i] for i in v)}
                for k, v in sorted(groups.items())
            },
        }
    arm = lambda its, ok: {"items": [{"id": rows[i]["id"], "correct": ok(i)} for i in its]}  # noqa: E731
    fake = {a: arm(n, lambda i, a=a: right[a][i]) for a in ("N", "S", "S2")}
    out["confirmatory"] = ae.holm_tests(fake, {"S2_vs_S": ("S2", "S"), "S2_vs_N": ("S2", "N")})
    ans = [i for i in clear if not asked["S2"][i]]
    out["K_vs_S2_right_code_when_answered"] = ad.paired(
        arm(ans, lambda i: right["K"][i]), arm(ans, lambda i: right["S2"][i])
    ) | {"status": "secondary, uncorrected"}
    dis = [i for i in clear if rows[i]["ptype"] == "distractor"]
    has = [bool(rk.CUE.search(rk.rg.fold(rows[i]["mention"]))) for i in dis]
    out["distractor_cue_coverage"] = {
        "with_listed_cue": {"n": sum(has), "asked": sum(asked["S2"][i] for i, h in zip(dis, has, strict=True) if h)},
        "without": {
            "n": has.count(False),
            "asked": sum(asked["S2"][i] for i, h in zip(dis, has, strict=True) if not h),
        },
    }
    neg_only = [i for i in unclear if rows[i]["ptype"] == "negated_only"]
    has = [bool(rk.CUE.search(rk.rg.fold(rows[i]["mention"]))) for i in neg_only]
    out["negated_only_cue_coverage"] = {
        k: {"n": has.count(v), "asked": sum(asked["S2"][i] for i, h in zip(neg_only, has, strict=True) if h is v)}
        for k, v in (("with_listed_cue", True), ("without", False))
    }
    cl: dict = {}
    for i in unclear:
        if rows[i]["ptype"] not in LISTED:
            continue
        e = cl.setdefault(rows[i]["ptype"], {"n": 0, "holds_all": 0, "exact_list": 0, "sizes": []})
        got, want = {c["sku"] for c in rk.candidates(sl, biz[i], s2[i])}, set(rows[i]["candidates"])
        e["n"] += 1
        e["holds_all"] += want <= got
        e["exact_list"] += want == got
        e["sizes"].append(len(got))
    for e in cl.values():
        s = sorted(e.pop("sizes"))
        e |= {"median_size": s[len(s) // 2], "max_size": s[-1]}
    out["question_candidates"] = cl
    c = out["arms"]["S2"]["criterion"]
    out["outcome"] = (
        "S2 is reported to the owner as an option" if (c or "").startswith("met") else "S2 does not meet the criterion"
    ) + "; the 0.90 floor and the configuration of record are unchanged"
    dst.write_text(json.dumps(out, indent=1, allow_nan=False, ensure_ascii=False) + "\n")
    for a, v in out["arms"].items():
        k, u = v["clear"], v["unclear"]
        e = k["exact_match_asked_counts_as_wrong"]
        print(
            f"{a:7} decisions {v['right_decision']['k']} | clear right {k['right_code']['k']}",
            f"wrong {k['silent_wrong_code']['k']} asked {k['asked']['k']} exact {e['correct']} {e['verdict']}",
            f"| unclear asked {u and (u['asked']['k'], u['earlier_kinds']['k'], u['new_kinds']['k'])}",
            f"| {v['criterion']}",
        )
    for t, x in out["confirmatory"].items():
        print(t, x["only_a"], x["only_b"], f"{x['p_holm']:.3g}", x["result"])
    for k in ("K_vs_S2_right_code_when_answered", "distractor_cue_coverage", "negated_only_cue_coverage"):
        print(k, out[k])
    print(cl, out["outcome"])


if __name__ == "__main__":
    main()
