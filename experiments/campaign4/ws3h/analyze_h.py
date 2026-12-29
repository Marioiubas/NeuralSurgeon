"""Campaign IV WS3h analysis (amendment A16).

    python analyze_h.py RAW THRESHOLDS OUT_JSON DATA

Primary: right decisions (right code on a clear item, asking on an unclear one) of V, M, S, L, C,
P, F vs N, exact McNemar, Holm over seven; the working criterion (asks on >= 0.90 of unclear and
<= 0.10 of clear items). Exact-match accuracy on clear items counts an asked item as not correct.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws3e"))
sys.path.insert(0, str(HERE))
import analyze_e as ae  # noqa: E402
import gates  # noqa: E402

ad, ws2 = ae.ad, gates.rg.ws2
ARMS = ("N", "V", "M", "S", "L", "C", "P", "F")
SEEN = ("noun_only", "family_only", "two_family")
UNSEEN = ("no_product", "unknown_family")


def rate(xs: list[bool]) -> dict:
    k, n = sum(xs), len(xs)
    return {"k": k, "n": n, "rate": k / n if n else None, "wilson95": list(ad.wilson(k, n)) if n else None}


def criterion(ask_u: dict, ask_c: dict) -> str:
    if ask_u["wilson95"][0] >= 0.90 and ask_c["wilson95"][1] <= 0.10:
        return "met (confirmed)"
    if ask_u["rate"] >= 0.90 and ask_c["rate"] <= 0.10:
        return "met on the point estimates"
    return "not met"


def main() -> None:
    raw, thr, dst, data = (Path(x) for x in sys.argv[1:5])
    d = ws2.load(data)
    rows = ws2.test_rows(d)
    if "clear" not in rows[0]:  # smoke on WS2 items: all are clear
        rows = [r | {"clear": True, "ptype": "smoke", "lang": "en", "candidates": None} for r in rows]
    th = json.loads(thr.read_text())["thresholds"]
    gen = {a: json.loads((raw / f"{a}.json").read_text())["items"] for a in ("N", "P", "F")}
    for v in gen.values():
        assert [i["id"] for i in v] == [r["id"] for r in rows]
    ta, sl = gates.ScoredTA(d), gates.Slots(d)
    key = [d["businesses"][r["business"]]["keys"]["sku"] for r in rows]
    skus = {b: {c["sku"] for c in cat} for b, cat in d["catalogs"].items()}
    code = {a: [gates.emitted_code(i["output"], k) for i, k in zip(v, key, strict=True)] for a, v in gen.items()}
    sims = [sl.sims(r["business"], r["email"]) for r in rows]
    prob = [i["code_min_prob"] or 0.0 for i in gen["N"]]
    n = range(len(rows))
    gate = {
        "V": [code["N"][i] not in skus[rows[i]["business"]] for i in n],
        "M": [ta.margin(rows[i]["business"], rows[i]["email"]) < th["M"]["threshold"][0] for i in n],
        "S": [sl.asks(sims[i], *th["S"]["threshold"]) for i in n],
        "L": [prob[i] < th["L"]["threshold"][0] for i in n],
    }
    gate["C"] = [
        sl.asks(sims[i], *th["C"]["threshold"][:2]) or prob[i] < th["C"]["threshold"][2] or gate["V"][i] for i in n
    ]
    src = {a: a if a in gen else "N" for a in ARMS}
    asked = {a: [code[src[a]][i] is None or (a in gate and gate[a][i]) for i in n] for a in ARMS}
    gold = [r["expected"][k] for r, k in zip(rows, key, strict=True)]
    exact = {a: [bool(gen[src[a]][i]["correct"]) and rows[i]["clear"] and not asked[a][i] for i in n] for a in ARMS}
    right = {
        a: [asked[a][i] if not rows[i]["clear"] else (not asked[a][i] and code[src[a]][i] == gold[i]) for i in n]
        for a in ARMS
    }
    clear = [i for i in n if rows[i]["clear"]]
    unclear = [i for i in n if not rows[i]["clear"]]
    out: dict = {"protocol": "CAMPAIGN_IV_PROTOCOL.md A16", "thresholds": th, "arms": {}}
    for a in ARMS:
        wrong = [not asked[a][i] and code[src[a]][i] != gold[i] for i in n]
        answered = [i for i in clear if not asked[a][i]]
        ac = rate([asked[a][i] for i in clear])
        au = rate([asked[a][i] for i in unclear]) if unclear else None
        by = {}
        for i in n:
            by.setdefault(f"{rows[i]['ptype']}:{rows[i]['lang']}", []).append(i)
        out["arms"][a] = {
            "right_decision": rate(right[a]),
            "clear": {
                "right_code": rate([right[a][i] for i in clear]),
                "silent_wrong_code": rate([wrong[i] for i in clear]),
                "asked": ac,
                "exact_match_asked_counts_as_wrong": ad.verdict(sum(exact[a][i] for i in clear), len(clear)),
                "exact_match_when_answered": rate([exact[a][i] for i in answered])
                | {"coverage": len(answered) / len(clear)},
            },
            "unclear": None
            if au is None
            else {
                "asked": au,
                "seen_kinds": rate([asked[a][i] for i in unclear if rows[i]["ptype"] in SEEN]),
                "unseen_kinds": rate([asked[a][i] for i in unclear if rows[i]["ptype"] in UNSEEN]),
            },
            "criterion": None if au is None else criterion(au, ac),
            "silent_wrong_per_100_requests": 100 * sum(wrong) / len(rows),
            "by_type": {
                k: {"n": len(v), "right_decision": sum(right[a][i] for i in v), "asked": sum(asked[a][i] for i in v)}
                for k, v in sorted(by.items())
            },
        }
    fake = {a: {"items": [{"id": rows[i]["id"], "correct": right[a][i]} for i in n]} for a in ARMS}
    out["confirmatory"] = ae.holm_tests(fake, {f"{a}_vs_N": (a, "N") for a in ARMS[1:]})
    lex = json.loads((HERE / "test_lexicon.json").read_text())
    tf, tn = th["S"]["threshold"]
    cl: dict = {}
    examples: dict = {}
    for i in unclear:
        r = rows[i]
        c = sl.candidates(r["business"], sims[i], tf, tn)
        examples.setdefault(
            f"{r['ptype']}:{r['lang']}", {"mention": r["mention"], "question": gates.question(lex, r["email"], c)}
        )
        if r["ptype"] in SEEN:
            e = cl.setdefault(r["ptype"], {"n": 0, "holds_all": 0, "exact_list": 0, "sizes": []})
            got = {x["sku"] for x in c}
            e["n"] += 1
            e["holds_all"] += set(r["candidates"]) <= got
            e["exact_list"] += set(r["candidates"]) == got
            e["sizes"].append(len(got))
    for e in cl.values():
        s = sorted(e.pop("sizes"))
        e |= {"median_size": s[len(s) // 2], "max_size": s[-1]}
    out["question_candidates"], out["question_examples"] = cl, examples
    met = [a for a in ARMS if (out["arms"][a]["criterion"] or "").startswith("met")]
    out["outcome"] = (f"options reported to the owner: {met}" if met else "no arm meets the working criterion") + (
        "; the 0.90 floor and the configuration of record are unchanged"
    )
    dst.write_text(json.dumps(out, indent=1, allow_nan=False, ensure_ascii=False) + "\n")
    for a in ARMS:
        v = out["arms"][a]
        c, u = v["clear"], v["unclear"]
        print(
            a,
            "right",
            v["right_decision"]["k"],
            "| clear: right",
            c["right_code"]["k"],
            "wrong",
            c["silent_wrong_code"]["k"],
            "asked",
            c["asked"]["k"],
            "exact",
            c["exact_match_asked_counts_as_wrong"]["correct"],
            "| unclear asked",
            u and (u["asked"]["k"], u["seen_kinds"]["k"], u["unseen_kinds"]["k"]),
            "|",
            v["criterion"],
        )
    for t, c in out["confirmatory"].items():
        print(t, c["only_a"], c["only_b"], f"{c['p_holm']:.3g}", c["result"])
    print(json.dumps(cl), out["outcome"])


if __name__ == "__main__":
    main()
