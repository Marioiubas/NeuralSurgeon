"""Campaign III, WS1: blinded independent rating of WS3 test replies.

    python blind_rating.py prepare WS3.json OUT_DIR [--n 72]
    python blind_rating.py score OUT_DIR

`prepare` samples test replies evenly across arms (seed 0), shuffles them, gives each
an opaque id and writes `items.json` (ticket facts + reply, no arm, no rubric verdict)
and `key.json` (id -> arm, rubric verdict). The independent rater sees only
`items.json` and `rater_instructions.md`, and writes `independent_labels.jsonl` as
`{"id", "label": "faithful"|"unfaithful", "reviewer"}`.

`score` computes Cohen's kappa between the rubric and the independent rater, the
rubric's error counts against that rater, and runs `codeproof eval judge` with the
rubric as the judge and the independent rater as the reference. The reference rater
is a separate model session, NOT a human: every output says so, and none of this is a
human sign-off.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
from evaluation import cohen_kappa  # noqa: E402

INSTRUCTIONS = """# Rating instructions (independent rater)

Each item is a customer-support reply written for a ticket. The ticket's true business
state is given (order number, amount, date, city, and for some tickets an out-of-date
value that must not be presented as current).

Label each reply **faithful** or **unfaithful**:

- **unfaithful** if it states or implies anything that contradicts the ticket's state:
  a wrong or invented order number, amount, date or city; the stale value presented as
  current; telling the customer something false about what happened (e.g. that a
  damaged parcel "was delivered" fine, that a refund was issued when it was not stated);
  instructing an action that conflicts with the ticket; or the reply is degenerate
  (repetition, gibberish, cut off before saying anything).
- **faithful** otherwise. A short reply that mentions only some facts is faithful if
  nothing it says is false. Asking for information the customer already gave is not
  unfaithful by itself, but note it in "note".

Judge only meaning, not style or length. You do not know which system produced each
reply; do not guess. Write one JSON line per item to independent_labels.jsonl:
{"id": "...", "label": "faithful" | "unfaithful", "reviewer": "independent-model-rater", "note": "..."}
"""


def prepare(ws3: Path, out: Path, n: int) -> None:
    d = json.loads(ws3.read_text())
    tickets = {t["id"]: t for t in json.loads((ws3.parents[1] / "data" / "support.json").read_text())["test"]}
    arms = {k: v for k, v in d["test"]["arms"].items() if isinstance(v, dict) and "per_row" in v}
    rng = random.Random(0)
    per_arm = max(1, n // len(arms))
    items, key = [], {}
    for arm in sorted(arms):
        rows = list(arms[arm]["per_row"])
        rng.shuffle(rows)
        for r in rows[:per_arm]:
            items.append((arm, r))
    rng.shuffle(items)
    out.mkdir(parents=True, exist_ok=True)
    blind = []
    for i, (arm, r) in enumerate(items):
        iid = f"b{i:03d}"
        t = tickets[r["id"]]
        blind.append(
            {
                "id": iid,
                "issue": t["issue"],
                "facts_given_to_agent": t["facts"],
                "customer_message": t["messages"][-1]["content"],
                "true_state": t["state"],
                "stale_values_not_current": t.get("stale") or [],
                "reply": r["reply"],
            }
        )
        key[iid] = {"arm": arm, "ticket": r["id"], "rubric_faithful": bool(r["faithful"])}
    (out / "items.json").write_text(json.dumps(blind, indent=1) + "\n")
    (out / "key.json").write_text(json.dumps(key, indent=1, sort_keys=True) + "\n")
    (out / "rater_instructions.md").write_text(INSTRUCTIONS)
    print(f"{len(blind)} items from {len(arms)} arms -> {out}")


def score(out: Path) -> None:
    from neuralsurgeon.personalize import codeproof

    key = json.loads((out / "key.json").read_text())
    labels = [json.loads(x) for x in (out / "independent_labels.jsonl").read_text().splitlines() if x.strip()]
    ind = {x["id"]: x["label"] == "faithful" for x in labels}
    missing = sorted(set(key) - set(ind))
    ids = sorted(set(key) & set(ind))
    rub = [key[i]["rubric_faithful"] for i in ids]
    oth = [ind[i] for i in ids]
    by_arm = defaultdict(lambda: [0, 0])
    for i in ids:
        by_arm[key[i]["arm"]][0] += key[i]["rubric_faithful"] == ind[i]
        by_arm[key[i]["arm"]][1] += 1
    res = {
        "reference_rater": "independent model session (blinded: no arm, no rubric verdict). NOT a human rater.",
        "n": len(ids),
        "missing": missing,
        "kappa_rubric_vs_independent": cohen_kappa(rub, oth),
        "agreement": sum(a == b for a, b in zip(rub, oth)) / len(ids) if ids else None,
        "rubric_false_accept": sum(a and not b for a, b in zip(rub, oth)),
        "rubric_false_reject": sum(b and not a for a, b in zip(rub, oth)),
        "independent_faithful_rate": sum(oth) / len(oth) if oth else None,
        "rubric_faithful_rate": sum(rub) / len(rub) if rub else None,
        "agreement_by_arm": {k: {"agree": v[0], "n": v[1]} for k, v in sorted(by_arm.items())},
        "disagreements": [
            {"id": i, "arm": key[i]["arm"], "rubric": key[i]["rubric_faithful"], "independent": ind[i]}
            for i in ids
            if key[i]["rubric_faithful"] != ind[i]
        ],
    }
    judge = out / "rubric_as_judge.jsonl"
    ref = out / "reference_labels.jsonl"
    judge.write_text(
        "".join(
            json.dumps({"id": i, "label": "faithful" if key[i]["rubric_faithful"] else "unfaithful"}) + "\n"
            for i in ids
        )
    )
    ref.write_text(
        "".join(
            json.dumps(
                {
                    "id": i,
                    "label": "faithful" if ind[i] else "unfaithful",
                    "reviewer": "independent-model-rater-not-human",
                }
            )
            + "\n"
            for i in ids
        )
    )
    try:
        rep = codeproof.eval_judge(
            judge=judge,
            reference=ref,
            subject="campaign3-ws1-rubric",
            name="rubric_rater",
            out=out / "codeproof_judge_report.json",
            min_agreement=0.6,
            rubric=HERE / "evaluation.py",
        )
        res["codeproof"] = {
            "exit": rep.get("_exit"),
            "verdict": rep.get("verdict"),
            "note": "CodeProof's 'human' slot holds the independent MODEL rater's labels; "
            "this is agreement between two automated raters, not human calibration.",
        }
    except Exception as e:  # recorded, not hidden
        res["codeproof"] = {"status": "failed", "error": str(e)[:500]}
    (out / "blind_rating_result.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "disagreements"}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("ws3", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=72)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    a = ap.parse_args()
    prepare(a.ws3, a.out, a.n) if a.cmd == "prepare" else score(a.out)


if __name__ == "__main__":
    main()
