"""WSP-4: a second count of the criteria, written apart from wsp4_score.py and using nothing of it.

python wsp4_recheck.py FACTS RAW_DIR SCORE.json      ends with an error if anything differs"""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from math import comb
from pathlib import Path
from typing import Any

Row = dict[str, Any]


def table(raw_dir: Path) -> dict[tuple[str, str, str], Row]:
    """(model, arm, set) -> file, for the sizes that the criteria use."""
    out = {}
    for path in raw_dir.glob("*.json"):
        r = json.loads(path.read_text())
        if len(r["facts"]) in (25, 50) and not (r["arm"] == "circuit" and r["set"] == "AB"):
            out[r["model"], r["arm"], r["set"]] = r
    return out


def right_of(r: Row, fact: str) -> int:
    return sum(r["said"][f"test/{fact}/{i}"] == r["wanted"][f"test/{fact}/{i}"] for i in range(4))


def share_same(r: Row, start: str) -> float:
    """Mean over companies or statements; all have equally many questions, so this is the plain share."""
    keys = [k for k in r["base"] if k.startswith(start + "/")]
    return sum(r["said"][k] == r["base"][k] for k in keys) / len(keys)


def flips(diffs: list[int]) -> float:
    """The same exact test by another way: for each size of difference, how many get a plus is binomial."""
    counts = {s: sum(abs(d) == s for d in diffs) for s in (1, 2, 3, 4)}
    seen, chance = sum(diffs), Fraction(0)
    n = sum(counts.values())
    for a in range(counts[1] + 1):
        for b in range(counts[2] + 1):
            for c in range(counts[3] + 1):
                for d in range(counts[4] + 1):
                    total = 2 * (a + 2 * b + 3 * c + 4 * d) - sum(s * m for s, m in counts.items())
                    if total >= seen:
                        ways = comb(counts[1], a) * comb(counts[2], b) * comb(counts[3], c) * comb(counts[4], d)
                        chance += Fraction(ways, 2**n)
    return float(chance)


def recount(facts: Row, raw_dir: Path) -> dict[str, Any]:
    t = table(raw_dir)
    ids = {s: [f["id"] for f in facts["facts"] if f["set"] == s] for s in "AB"}

    def total(arm: str) -> list[int]:
        return [right_of(t["small", arm, s], f) for s in "AB" for f in ids[s]]

    new, old = total("circuit"), total("rome")
    base = t["small", "none", "AB"]
    none = [right_of(base, f) for s in "AB" for f in ids[s]]
    p = flips([a - b for a, b in zip(new, old)])
    say = [share_same(t["small", "circuit", s], "statements") for s in "AB"]
    ppl = [t["small", "circuit", s]["perplexity"] / base["perplexity"] - 1 for s in "AB"]
    comp = [share_same(t["small", "circuit", s], "others") for s in "AB"]
    low = [sum(x) / 200 for x in (total("swap"), total("random"), none)]
    behind = (sum(new) - sum(total("retrieval"))) / 200
    back = t["small", "restored", "AB"]
    clean = back["weights_now"] == back["weights_before"] == base["weights_now"]
    for path in raw_dir.glob("*.json"):
        r = json.loads(path.read_text())
        if "neurons" in r:
            clean = clean and set(r["neurons"]) == set(r["changed"])
    return {
        "W1": (p < 0.05, [p]),
        "W2": (min(say) >= 0.9 and max(ppl) <= 0.02, [*say, *ppl]),
        "W3": (min(comp) >= 0.9, comp),
        "W4": (max(low) <= 0.05, low),
        "W5": (clean, []),
        "W6": (behind >= -0.05, [behind]),
    }


def compare(mine: dict[str, Any], c: Row) -> list[str]:
    theirs = {
        "W1": [c["W1"]["p"]],
        "W2": [*c["W2"]["statements_same"], *c["W2"]["perplexity_change"]],
        "W3": c["W3"]["others_same"],
        "W4": [c["W4"]["test"][k] for k in ("swap", "random", "none")],
        "W5": [],
        "W6": [c["W6"]["difference"]],
    }
    bad = []
    for name, (ok, numbers) in mine.items():
        if c[name]["met"] != ("met" if ok else "not met"):
            bad.append(f"{name}: {c[name]['met']} against {ok}")
        if len(numbers) != len(theirs[name]) or any(abs(a - b) > 1e-9 for a, b in zip(numbers, theirs[name])):
            bad.append(f"{name}: {numbers} against {theirs[name]}")
    return bad


def main() -> None:
    facts, raw_dir, scored = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), Path(sys.argv[3])
    mine = recount(facts, raw_dir)
    bad = compare(mine, json.loads(scored.read_text())["criteria"])
    print(json.dumps({k: {"met": v[0], "numbers": v[1]} for k, v in mine.items()}, indent=1))
    print("differences:", bad or "none")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
