"""WSP-4: score the raw files. Standard library only.

python wsp4_score.py FACTS RAW_DIR OUT.json"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

Row = dict[str, Any]
MARGIN, KEEP, PPL, CHANCE, ALPHA = 0.05, 0.90, 0.02, 0.05, 0.05
DRAWS = 10_000


def hits(raw: Row) -> dict[str, bool]:
    return {k: raw["said"][k] == v for k, v in raw["wanted"].items()}


def by_fact(raw: Row, part: str) -> dict[str, float]:
    """Share of right answers of each fact over its questions of one part."""
    got = defaultdict(list)
    for k, ok in hits(raw).items():
        name, fact = k.split("/")[:2]
        if name == part:
            got[fact].append(ok)
    return {f: sum(v) / len(v) for f, v in sorted(got.items())}


def kept(raw: Row, part: str) -> dict[str, float]:
    """Share of unchanged answers for each other company, or for each general statement."""
    got = defaultdict(list)
    for k, base in raw["base"].items():
        name, unit = k.split("/")[:2]
        if name == part:
            got[unit].append(raw["said"][k] == base)
    return {u: sum(v) / len(v) for u, v in sorted(got.items())}


def mean(v: Any) -> float | None:
    v = list(v)
    return sum(v) / len(v) if v else None


def interval(values: list[float]) -> list[float] | None:
    """95%, from drawing the units again."""
    if not values:
        return None
    r, n = random.Random(0), len(values)
    m = sorted(sum(r.choices(values, k=n)) / n for _ in range(DRAWS))
    return [m[int(0.025 * DRAWS)], m[int(0.975 * DRAWS) - 1]]


def sign_flip(diffs: list[float]) -> float:
    """Exact and one-sided: how often is the sum at least this large if every sign were a coin toss?"""
    steps = [round(abs(d) * 4) for d in diffs]
    seen = round(sum(diffs) * 4)
    ways = {0: 1}
    for s in steps:
        new: dict[int, int] = defaultdict(int)
        for total, n in ways.items():
            new[total + s] += n
            new[total - s] += n
        ways = new
    return sum(n for total, n in ways.items() if total >= seen) / 2 ** len(steps)


def part(values: dict[str, float]) -> Row:
    v = list(values.values())
    return {"share": mean(v), "interval": interval(v), "units": len(v)}


def arm(raws: list[Row]) -> Row:
    """One arm at one size, over its sets."""
    out: Row = {"files": len(raws)}
    for name in ("main", "construct", "test", "use"):
        out[name] = part({k: v for r in raws for k, v in by_fact(r, name).items()})
    out["others_same"] = part(_joined(raws, "others"))
    out["statements_same"] = part(_joined(raws, "statements"))
    out["by_set"] = {
        r["set"]: {
            "test": mean(by_fact(r, "test").values()),
            "others_same": mean(kept(r, "others").values()),
            "statements_same": mean(kept(r, "statements").values()),
            "perplexity": r["perplexity"],
        }
        for r in raws
    }
    out["seconds_solving"] = [r.get("seconds_solving") for r in raws] if len(raws) <= 2 else _mean_time(raws)
    return out


def _mean_time(raws: list[Row]) -> float | None:
    return mean(r["seconds_solving"] for r in raws if r.get("seconds_solving") is not None)


def _joined(raws: list[Row], name: str) -> dict[str, float]:
    """The same companies are asked under both sets: one value for each, the mean."""
    got = defaultdict(list)
    for r in raws:
        for u, v in kept(r, name).items():
            got[u].append(v)
    return {u: sum(v) / len(v) for u, v in got.items()}


def begins(pieces: list[int], answer: tuple[int, ...]) -> bool:
    n = min(len(pieces), len(answer))
    return tuple(pieces[:n]) == answer[:n]


def met(ok: bool | None) -> str:
    return "not measured" if ok is None else "met" if ok else "not met"


def score(facts: Row, raws: list[Row]) -> Row:
    groups: dict[tuple[str, str, int], list[Row]] = defaultdict(list)
    for r in raws:
        groups[r["model"], r["arm"], len(r["facts"])].append(r)
    arms = {"/".join(map(str, k)): arm(sorted(v, key=lambda r: r["set"])) for k, v in sorted(groups.items())}
    out: Row = {
        "schema": "wsp4-score/v1",
        "facts": len(facts["facts"]),
        "arms": arms,
        "criteria": {},
        "comparisons": {},
    }
    c = out["criteria"]

    def tests(name: str, n: int = 25, model: str = "small", what: str = "test") -> dict[str, float]:
        return {k: v for r in groups.get((model, name, n), []) for k, v in by_fact(r, what).items()}

    def compare(a: dict[str, float], b: dict[str, float]) -> Row | None:
        if not a or set(a) != set(b):
            return None
        d = [a[f] - b[f] for f in a]
        return {
            "units": len(d), "difference": mean(d), "interval": interval(d), "p": sign_flip(d),
            "better": sum(x > 0 for x in d), "worse": sum(x < 0 for x in d),
        }  # fmt: skip

    circuit = groups.get(("small", "circuit", 25), [])
    base = groups.get(("small", "none", 50), [{}])[0].get("perplexity")
    for name in ("rome", "memit", "retrieval", "oracle"):
        out["comparisons"][name] = compare(tests("circuit"), tests(name))
    out["comparisons"]["rome, each fact alone"] = compare(tests("circuit", 1), tests("rome", 1))
    out["comparisons"]["retrieval, middle model"] = compare(
        tests("circuit", model="middle"), tests("retrieval", model="middle")
    )
    first = out["comparisons"]["rome"]
    full = first is not None and first["units"] == len(facts["facts"])
    c["W1"] = {"met": met(first["p"] < ALPHA if full else None), "p": first and first["p"]}
    say = [mean(kept(r, "statements").values()) for r in circuit]
    ppl = [r["perplexity"] / base - 1 for r in circuit] if base else []
    ok = len(say) == len(ppl) == 2
    c["W2"] = {
        "met": met(all(x >= KEEP for x in say) and all(x <= PPL for x in ppl) if ok else None),
        "statements_same": say,
        "perplexity_change": ppl,
    }
    same = [mean(kept(r, "others").values()) for r in circuit]
    c["W3"] = {"met": met(all(x >= KEEP for x in same) if len(same) == 2 else None), "others_same": same}
    low = {n: mean(tests(n, k).values()) for n, k in (("swap", 25), ("random", 25), ("none", 50))}
    c["W4"] = {"met": met(None if None in low.values() else all(v <= CHANCE for v in low.values())), "test": low}
    mine = [r for r in raws if r["arm"] in ("circuit", "swap", "random")]
    back = [r for r in raws if r["arm"] == "restored"]
    other_layers = [r for r in mine if r["changed"] != sorted(r["neurons"])]
    c["W5"] = {
        "met": met(all(r["weights_now"] == r["weights_before"] for r in back) and not other_layers if back else None),
        "restored": len(back),
        "edits_checked": len(mine),
        "edits_that_changed_other_neurons": len(other_layers),
    }
    r = out["comparisons"]["retrieval"]
    c["W6"] = {"met": met(None if r is None else r["difference"] >= -MARGIN), "difference": r and r["difference"]}
    leaks, asked, answers = 0, 0, {tuple(v) for q in circuit for k, v in q["wanted"].items() if k.startswith("main")}
    for q in circuit:
        inside = {tuple(v) for k, v in q["wanted"].items() if k.startswith("main")} & answers
        for k, b in q["base"].items():
            if k.startswith("others"):
                asked += 1
                now, before = q["said"][k], b
                leaks += any(begins(now, a) and not begins(before, a) for a in inside)
    out["other_companies_given_a_new_fact"] = {"asked": asked, "leaks": leaks}
    out["written_as_first_choices"] = {
        f"{q['model']}/{q['set']}": _agree(q) for q in raws if q.get("written") and q["arm"] == "circuit"
    }
    return out


def _agree(q: Row) -> Row:
    """Does the ordinary way of writing give the wanted answer exactly where the first choices do?"""
    want = q["wanted_text"]
    same = [(q["written"][k] == want[k]) == (q["said"][k] == q["wanted"][k]) for k in q["written"]]
    return {"asked": len(same), "agree": sum(same)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("facts", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    raws = [json.loads(p.read_text()) for p in sorted(a.raw.glob("*.json"))]
    result = score(json.loads(a.facts.read_text()), raws)
    a.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(json.dumps(result["criteria"], indent=1))


if __name__ == "__main__":
    main()
