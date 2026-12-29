"""Campaign IV WS3i analysis (amendment A17).

python analyze_i.py WS3I_RAW WS3G_RAW OUT_JSON WS3G_DATA
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws3e"))
import analyze_e as ae  # noqa: E402

ad = ae.ad
SPLITS = ("test_seen", "test_unseen_sku", "test_unseen_biz")
FIELDS = ("order", "sku", "quantity", "action")
TESTS = {"OG_vs_OA": ("OG", "OA"), "OA_vs_OS": ("OA", "OS"), "OS_vs_O": ("OS", "O")}


def main() -> None:
    raw, g_raw, dst, data = (Path(x) for x in sys.argv[1:5])
    biz = json.loads((data / "businesses.json").read_text())
    exp = {r["id"]: r for s in SPLITS for r in json.loads((data / f"{s}.json").read_text())}
    arms = {a: json.loads((raw / f"{a}.json").read_text()) for a in ("OG", "OA", "OS")}
    ids = [i["id"] for i in arms["OG"]["items"]]
    for a in ("TA", "O"):
        by = {i["id"]: i for i in json.loads((g_raw / f"{a}.json").read_text())["items"]}
        arms[a] = {"items": [by[i] for i in ids if i in by]}
        assert len(arms[a]["items"]) == len(ids)
    field: dict = {}
    for a, v in arms.items():
        assert [i["id"] for i in v["items"]] == ids
        field[a] = {}
        for i in v["items"]:
            r = exp[i["id"]]
            keys = biz[r["business"]]["keys"]
            try:
                got = json.loads(i["output"])
                got = got if isinstance(got, dict) else {}
            except json.JSONDecodeError:
                got = {}
            field[a][i["id"]] = {f: got.get(keys[f]) == r["expected"][keys[f]] for f in FIELDS}
    types = {i: exp[i]["ptype"] for i in ids}
    out: dict = {"protocol": "CAMPAIGN_IV_PROTOCOL.md A17", "arms": {}}
    for a, v in arms.items():
        good = ad.ok(v)
        by_type = {}
        for t in sorted(set(types.values())):
            its = [i for i in ids if types[i] == t]
            by_type[t] = {"n": len(its), "exact": sum(good[i] for i in its)}
            by_type[t] |= {f: sum(field[a][i][f] for i in its) for f in FIELDS}
        out["arms"][a] = {
            **ad.verdict(sum(good.values()), len(ids)),
            "fields": {f: sum(field[a][i][f] for i in ids) for f in FIELDS},
            "by_type": by_type,
        }
        out["arms"][a]["verdict"] = out["arms"][a]["verdict"].replace("fresh items", "WS3g's seen items")
    code = {a: {"items": [{"id": i, "correct": field[a][i]["sku"]} for i in ids]} for a in arms}
    out["code_field_tests"] = ae.holm_tests(code, TESTS)
    t = out["code_field_tests"]
    better = lambda name: t[name]["significant"] and t[name]["only_a"] > t[name]["only_b"]  # noqa: E731
    if better("OS_vs_O"):
        out["ws3g_explanation"] = "supported: with order randomized, TA's rivals are easier than the hybrid's"
    elif better("OA_vs_OS"):
        out["ws3g_explanation"] = (
            "wrong as stated: the order of the rows matters, the choice of rivals was not distinguished"
        )
    else:
        out["ws3g_explanation"] = "not established"
    ta, oa, og = (ad.ok(arms[a]) for a in ("TA", "OA", "OG"))
    dec: dict = {}
    for i in ids:
        if ta[i]:
            continue
        c = "retrieval" if oa[i] else "choosing among rivals" if og[i] else "extraction"
        dec.setdefault("all", Counter())[c] += 1
        dec.setdefault(types[i], Counter())[c] += 1
    out["TA_error_decomposition"] = {k: dict(v) for k, v in dec.items()}
    wrong_og = [i for i in ids if not og[i]]
    out["OG_wrong_fields"] = {f: sum(not field["OG"][i][f] for i in wrong_og) for f in FIELDS} | {
        "items": len(wrong_og)
    }
    out["outcome"] = "descriptive; no configuration change and no fine-tuning"
    dst.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    for a, v in out["arms"].items():
        print(a, v["correct"], "/", v["n"], [round(x, 3) for x in v["wilson95"]], v["verdict"], v["fields"])
        print("  ", {k: (x["exact"], x["sku"], x["action"], x["n"]) for k, x in v["by_type"].items()})
    for k, c in t.items():
        print(k, c["correct_a"], c["correct_b"], c["only_a"], c["only_b"], f"{c['p_holm']:.3g}", c["result"])
    print(out["ws3g_explanation"], out["TA_error_decomposition"], out["OG_wrong_fields"])


if __name__ == "__main__":
    main()
