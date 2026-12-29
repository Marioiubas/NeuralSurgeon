"""CKP-2: looked at after the result was known. It decides nothing.

    python ckp2_afterwards.py OUT      # reads OUT/raw, writes OUT/afterwards.json

1. Worlds in which almost every example has the same class: a fault in the labels can change nothing there.
   Do the answers depend on them?
2. What does each program cost on healthy runs, and how often is it 100 steps or more worse than `perfect`?
"""

from __future__ import annotations

import gzip
import json
import statistics
import sys
from pathlib import Path

import torch
from ckp2_judge import PROGRAMS, costs, judge, valid
from ckp2_world import FAMILIES, World


class NotTrained(World):
    """The examples of a world without its training run."""

    def __init__(self, line: dict):
        self.fit = False
        try:
            super().__init__(line["family"], line["seed"], line["worlds_drawn"] - 1)
        except StopIteration:
            assert self.cfg == line["settings"]

    def step(self, *_) -> None:
        raise StopIteration  # the examples exist, the training would begin now


def largest_class(line: dict) -> float:
    y = NotTrained(line).val[1].flatten()
    return float(torch.bincount(y).max() / len(y))


def main() -> None:
    out = Path(sys.argv[1])
    lines = [json.loads(gzip.decompress(f.read_bytes())) for f in sorted((out / "raw").glob("*.json.gz"))]
    share = {x["case"]: largest_class(x) for x in lines}
    cases, healthy = ([x for x in lines if (x["kind"] == "healthy") == h] for h in (False, True))
    broken = {x["case"] for x in lines if valid(x)}
    parts = {
        "all": cases,
        "without the cases that break V1": [x for x in cases if x["case"] not in broken],
        "largest class below 95%": [x for x in cases if share[x["case"]] < 0.95],
        "largest class below 90%": [x for x in cases if share[x["case"]] < 0.90],
    }
    answers = {}
    for name, part in parts.items():
        r = judge(part, healthy)
        f = r["rules"]["check"]
        answers[name] = {
            "cases": len(part),
            "average_lost": r["average_lost"],
            "room": f["F2"]["room"],
            "share_closed": f["F2"]["share_closed"],
            "F2": f["F2"]["answer"],
            "p_best_loss": f["F2"]["against"]["best-loss"]["p"],
            "F3": f["F3"]["holds"],
            "F4": r["F4"]["holds"],
        }
    worse = {p: [costs(x)[x["choices"][p]["snapshot"]] - min(costs(x).values()) for x in cases] for p in PROGRAMS}
    res = {
        "largest_class_of_the_broken_cases": {c: share[c] for c in sorted(broken)},
        "worlds_with_a_largest_class_of_95_percent_or_more": {
            f: [sum(share[x["case"]] >= 0.95 for x in lines if x["family"] == f), sum(x["family"] == f for x in lines)]
            for f in FAMILIES
        },
        "answers": answers,
        "steps_thrown_away_on_healthy_runs": {
            p: statistics.mean(costs(x)[x["choices"][p]["snapshot"]] - costs(x)[1500] for x in healthy)
            for p in PROGRAMS
        },
        "faulty_cases_100_steps_or_more_worse_than_perfect": {p: sum(v >= 100 for v in w) for p, w in worse.items()},
        "check_against_best_loss_case_by_case": {
            "better": sum(a < b for a, b in zip(worse["check"], worse["best-loss"], strict=True)),
            "worse": sum(a > b for a, b in zip(worse["check"], worse["best-loss"], strict=True)),
            "equal": sum(a == b for a, b in zip(worse["check"], worse["best-loss"], strict=True)),
        },
    }
    (out / "afterwards.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
