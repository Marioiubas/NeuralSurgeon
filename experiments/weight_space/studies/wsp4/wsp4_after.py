"""WSP-4, chosen after the results were seen; decides nothing. Standard library only.

By arm: test wordings by kind of question, the first piece alone, answers of one piece and longer ones, and how often a
question about another company gets an answer that belongs to a written (or, for prompts, a listed) fact.

python wsp4_after.py FACTS RAW_DIR OUT.json"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

Row = dict[str, Any]


def mean(v: list[bool]) -> float | None:
    return sum(v) / len(v) if v else None


def begins(said: list[int], answer: list[int]) -> bool:
    n = min(len(said), len(answer))
    return said[:n] == answer[:n]


def describe(raws: list[Row], kind: dict[str, str]) -> Row:
    kinds, first, one, more = defaultdict(list), [], [], []
    asked = spilled = 0
    for r in raws:
        for k, want in r["wanted"].items():
            part, fact = k.split("/")[:2]
            if part == "test":
                right = r["said"][k] == want
                kinds[kind[fact]].append(right)
                first.append(r["said"][k][:1] == want[:1])
                (one if len(want) == 1 else more).append(right)
        answers = [v for k, v in r["wanted"].items() if k.startswith("main/")]
        for k, before in r["base"].items():
            if k.startswith("others/") and k in r["said"]:
                asked += 1
                spilled += any(begins(r["said"][k], a) and not begins(before, a) for a in answers)
    return {
        "test_by_kind": {k: mean(v) for k, v in sorted(kinds.items())},
        "test_first_piece": mean(first),
        "test_answers_of_one_piece": mean(one),
        "test_longer_answers": mean(more),
        "others_asked": asked,
        "others_given_a_new_fact": spilled if asked else None,
    }


def after(facts: Row, raws: list[Row]) -> Row:
    kind = {f["id"]: f["kind"] for f in facts["facts"]}
    groups = defaultdict(list)
    for r in raws:
        if r["arm"] != "restored":
            groups[r["model"], r["arm"], len(r["facts"])].append(r)
    arms = {"/".join(map(str, k)): describe(v, kind) for k, v in sorted(groups.items())}
    return {"schema": "wsp4-after/v1", "note": "chosen after the results were seen; decides nothing", "arms": arms}


if __name__ == "__main__":
    raws = [json.loads(p.read_text()) for p in sorted(Path(sys.argv[2]).glob("*.json"))]
    made = after(json.loads(Path(sys.argv[1]).read_text()), raws)
    Path(sys.argv[3]).write_text(json.dumps(made, indent=1, allow_nan=False) + "\n")
