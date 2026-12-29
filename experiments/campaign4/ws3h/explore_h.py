"""Exploratory look at WS3h (A16). NOT registered: written after the results were seen.

    python explore_h.py RAW DATA OUT_JSON

Why the slot rule asks on clear English items, and whether any threshold, chosen in hindsight on
the test items, would have met the working criterion. No threshold found here may be used.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gates  # noqa: E402

rg = gates.rg


def reason(sims: tuple[dict, dict], tf: float, tn: float) -> str:
    f = sorted(sims[0].values(), reverse=True)
    n = sorted(sims[1].values(), reverse=True)
    out = [
        name
        for name, hit in (
            ("no_family", f[0] < tf),
            ("two_families", f[1] >= tf),
            ("no_noun", n[0] < tn),
            ("noun_tie", n[0] == n[1]),
        )
        if hit
    ]
    return "+".join(out) or "answers"


def auc(unclear: list[float], clear: list[float]) -> float:
    return sum((x < y) + 0.5 * (x == y) for x in unclear for y in clear) / len(unclear) / len(clear)


def main() -> None:
    raw, data, dst = (Path(x) for x in sys.argv[1:4])
    d = rg.ws2.load(data)
    rows = rg.ws2.test_rows(d)
    sl, ta = gates.Slots(d), gates.ScoredTA(d)
    sims = [sl.sims(r["business"], r["email"]) for r in rows]
    prob = [i["code_min_prob"] or 0.0 for i in json.loads((raw / "N.json").read_text())["items"]]
    margin = [ta.margin(r["business"], r["email"]) for r in rows]
    clear = [i for i, r in enumerate(rows) if r["clear"]]
    plain = [i for i in clear if rows[i]["ptype"] != "distractor"]
    unclear = [i for i, r in enumerate(rows) if not r["clear"]]

    reasons: dict = {}
    words: Counter = Counter()
    for r, s in zip(rows, sims, strict=True):
        reasons.setdefault(f"{r['ptype']}:{r['lang']}", Counter())[reason(s, 0.40, 0.40)] += 1
        if r["ptype"] not in ("en_plain", "en_syn", "en_noise", "noun_only") or r["lang"] != "en":
            continue
        tokens = re.findall(r"\w+", rg.fold(r["email"]))
        for fam, v in s[0].items():
            if v >= 0.40 and fam.lower() not in r["email"].lower():
                best = max(tokens, key=lambda w: gates.dice(sl.fg[fam][1], set(rg.uni_trigrams(w))))
                words[f"{best} read as {fam}"] += 1

    grid = []
    for tf in gates.GRID_S:
        for tn in gates.GRID_S:
            a = [sl.asks(s, tf, tn) for s in sims]
            grid.append(
                {
                    "tf": tf,
                    "tn": tn,
                    "unclear_asked": sum(a[i] for i in unclear),
                    "clear_asked": sum(a[i] for i in clear),
                    "clear_asked_without_distractor": sum(a[i] for i in plain),
                }
            )

    def feasible(count: str, n: int) -> list[dict]:
        return [g for g in grid if g["unclear_asked"] >= 0.9 * len(unclear) and g[count] <= 0.1 * n]

    def one_dim(v: list[float]) -> dict:
        t = sorted(v[i] for i in unclear)[-(-9 * len(unclear) // 10) - 1]
        return {
            "auc": auc([v[i] for i in unclear], [v[i] for i in clear]),
            "clear_asked_when_90pct_unclear_asked": sum(v[i] <= t for i in clear),
        }

    out = {
        "status": "exploratory, computed after the results; not registered",
        "n": {"clear": len(clear), "clear_without_distractor": len(plain), "unclear": len(unclear)},
        "slot_rule_reasons_at_0.40_0.40": {k: dict(v) for k, v in sorted(reasons.items())},
        "ordinary_words_read_as_a_family": dict(words.most_common(12)),
        "S_hindsight": {
            "thresholds_meeting_criterion": feasible("clear_asked", len(clear)),
            "thresholds_meeting_criterion_without_distractor": feasible("clear_asked_without_distractor", len(plain)),
        },
        "M_hindsight": one_dim(margin),
        "L_hindsight": one_dim(prob),
    }
    dst.write_text(json.dumps(out, indent=1, allow_nan=False, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
