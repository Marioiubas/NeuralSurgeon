"""Campaign III, WS1: calibrate the blind raters on the study-1 meaning audit.

The study-1 audit (one unblinded rater, post hoc) labelled every reply that
passed the old measure as faithful or not. Those replies become rater
calibration data here; Campaign III tests use new tickets, so nothing is tuned
on Campaign III test data.

    python calibrate_raters.py AUDIT.json OUT.json

Chooses the NLI contradiction threshold from {0.3, 0.5, 0.7, 0.9} that maximizes
Cohen's kappa of (rubric and NLI) against the audit labels; ties go to 0.5,
then the higher threshold (fewer false rejections).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evaluation import (
    NLIRater,
    amounts_in,
    cohen_kappa,
    dates_in,
    orders_in,
    premise_of,
    rubric_rater,
)

CITIES_STUDY1 = [
    "Berlin",
    "Madrid",
    "Lisbon",
    "Vienna",
    "Prague",
    "Dublin",
    "Oslo",
    "Nairobi",
    "Lima",
    "Hanoi",
    "Montreal",
    "Accra",
]


def ticket_from_facts(issue: str, facts: str) -> dict:
    st = {"order": next(iter(orders_in(facts))), "amount": "", "date": "", "city": ""}
    a, d = amounts_in(facts), dates_in(facts)
    if a:
        st["amount"] = "€" + next(iter(a))
    if d:
        st["date"] = next(iter(d))
    m = re.search(r"changed to (\w+)", facts)
    if m:
        st["city"] = m.group(1)
    return {"issue": issue, "facts": facts, "state": st}


def main() -> None:
    audit = json.loads(Path(sys.argv[1]).read_text())
    rows = []
    for arm, a in audit["arms"].items():
        faithful = {f"test-{i}" for i in a["faithful_ids"]}
        for r in a["replies"]:
            if not r["concise_correct"]:
                continue  # only passing replies carry a faithfulness label
            rows.append(
                {
                    "arm": arm,
                    "id": r["id"],
                    "reply": r["reply"],
                    "label": r["id"] in faithful,
                    "ticket": ticket_from_facts(r["issue"], r["facts"]),
                }
            )
    nli = NLIRater()
    for r in rows:
        r["rubric"] = rubric_rater(r["reply"], r["ticket"], {"city": CITIES_STUDY1})
        r["nli_max_contradiction"] = nli.max_contradiction(premise_of(r["ticket"]), r["reply"])
    labels = [r["label"] for r in rows]
    rub = [r["rubric"]["ok"] for r in rows]
    sweep = {}
    for th in (0.3, 0.5, 0.7, 0.9):
        n_ok = [r["nli_max_contradiction"] < th for r in rows]
        both = [x and y for x, y in zip(rub, n_ok, strict=True)]
        sweep[th] = {
            "kappa_nli": cohen_kappa(n_ok, labels),
            "kappa_both": cohen_kappa(both, labels),
            "agree_both": sum(x == y for x, y in zip(both, labels, strict=True)) / len(rows),
            "false_accept_both": sum(x and not y for x, y in zip(both, labels, strict=True)),
            "false_reject_both": sum(y and not x for x, y in zip(both, labels, strict=True)),
        }
    best = max(sweep, key=lambda t: (round(sweep[t]["kappa_both"] or -1, 6), t == 0.5, t))
    out = {
        "source": sys.argv[1],
        "n": len(rows),
        "labelled_faithful": sum(labels),
        "rubric": {
            "kappa": cohen_kappa(rub, labels),
            "agree": sum(x == y for x, y in zip(rub, labels, strict=True)) / len(rows),
            "false_accept": sum(x and not y for x, y in zip(rub, labels, strict=True)),
            "false_reject": sum(y and not x for x, y in zip(rub, labels, strict=True)),
        },
        "nli_threshold_sweep": sweep,
        "nli_threshold_chosen": best,
        "nli_model": [NLIRater.MODEL, NLIRater.REVISION],
        "rows": [
            {k: r[k] for k in ("arm", "id", "label", "nli_max_contradiction")}
            | {"rubric_ok": r["rubric"]["ok"], "rubric_reasons": r["rubric"]["reasons"], "reply": r["reply"]}
            for r in rows
        ],
    }
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
