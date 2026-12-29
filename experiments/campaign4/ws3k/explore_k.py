"""Exploratory look at WS3k (A20). NOT registered: written after the results were seen.

python explore_k.py RAW DATA OUT_JSON
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rules_k as rk  # noqa: E402

ws2, gates = rk.rg.ws2, rk.gates


def pattern_of(mention: str, patterns: list[str]) -> str:
    for p in patterns:
        if re.fullmatch(re.sub(r"\\\{\w+\\\}", "(.+)", re.escape(p)), mention):
            return p
    raise ValueError(mention)


def main() -> None:
    raw, data, dst = (Path(x) for x in sys.argv[1:4])
    d = ws2.load(data)
    rows = ws2.test_rows(d)
    items = json.loads((raw / "N.json").read_text())["items"]
    lex = json.loads((HERE / "test_lexicon.json").read_text())
    sl = gates.Slots(d)
    phrase: dict = {}
    spurious: Counter = Counter()
    field: dict = {}
    verbs: dict = {}
    core = {"clear": [0, 0], "unclear": [0, 0]}
    for r, it in zip(rows, items, strict=True):
        s = rk.slots(sl, r["business"], r["email"])
        ask = rk.asks(s)
        keys = d["businesses"][r["business"]]["keys"]
        code = gates.emitted_code(it["output"], keys["sku"])
        if r["ptype"] in ("distractor", "negated_only"):
            pats = lex["contrast" if r["clear"] else "negated_only"][r["lang"]]
            e = phrase.setdefault(f"{r['ptype']}:{r['lang']}", {}).setdefault(
                pattern_of(r["mention"], pats), {"n": 0, "rule_asks": 0, "model_right_code": 0}
            )
            e["n"] += 1
            e["rule_asks"] += ask
            e["model_right_code"] += code == r["expected"][keys["sku"]]
        else:
            c = core["clear" if r["clear"] else "unclear"]
            c[0] += ask
            c[1] += 1
        if r["ptype"] == "family_only" and not ask:
            spurious[f"{r['mention'].split(' ', 1)[1]} read as {max(s[1], key=s[1].get)}"] += 1
        if r["clear"]:
            try:
                got = json.loads(it["output"])
            except json.JSONDecodeError:
                got = {}
            f = field.setdefault(r["lang"], Counter())
            f["n"] += 1
            for name, k in keys.items():
                f[name] += got.get(k) == r["expected"][k]
            if r["lang"] == "el":
                v = next(v for vs in lex["el_verbs"].values() for v in vs if f"{v} {r['mention']}" in r["email"])
                x = verbs.setdefault(v, [0, 0])
                x[0] += got.get(keys["action"]) == r["expected"][keys["action"]]
                x[1] += 1
    out = {
        "status": "exploratory, computed after the results; not registered",
        "S2_without_exclusion_phrases": {k: {"asked": a, "n": n} for k, (a, n) in core.items()},
        "by_phrase": phrase,
        "family_only_not_asked": dict(spurious),
        "model_fields_on_clear_items": {k: dict(v) for k, v in field.items()},
        "greek_action_right_by_verb": verbs,
    }
    dst.write_text(json.dumps(out, indent=1, allow_nan=False, ensure_ascii=False) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=None))


if __name__ == "__main__":
    main()
