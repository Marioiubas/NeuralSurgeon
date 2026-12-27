"""Scores the pilot from the stored answers.

    python ncc_score.py OUT > result.json

Reads the right answers from `right.json`, which the two programs and the reader have agreed on, and asks no model."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).resolve().parent)]
from ncc_business import SIDE, same  # noqa: E402

Json = dict[str, Any]
ARMS = ("compiled", "compiled-without-model", "reference", "direct", "free")
CLEAR, CLEAR_EACH, MOST_WITHOUT, BETTER, SOLVABLE, RUNS, AS_GOOD = 0.85, 0.70, 0.75, 0.10, 0.90, 0.95, 0.05


def kind(answer: Json) -> str:
    return answer["do"] if answer["do"] in SIDE else "command"


def share(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def count(found: Json, right: Json, messages: list[Json]) -> Json:
    """One arm in one business, over the messages that count and that it was asked."""
    n: Counter[str] = Counter()
    split: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for m in messages:
        gold, got = right[m["id"]], found.get(m["id"])
        if gold is None or got is None:
            continue
        good, acts = same(got["answer"], gold), bool(got["answer"]) and kind(got["answer"]) == "command"
        n["asked"] += 1
        n["right"] += good
        n["valid"] += got["answer"] is not None
        n["wrong_commands"] += acts and not good
        n["undecided"] += kind(gold) == "not_decided"
        n["acts_on_undecided"] += acts and kind(gold) == "not_decided"
        for key in (f"language {m['language']}", f"answer {kind(gold)}"):
            split[key][0] += good
            split[key][1] += 1
    keys = ("asked", "right", "valid", "wrong_commands", "undecided", "acts_on_undecided")
    return {k: n[k] for k in keys} | {"split": {k: split[k] for k in sorted(split)}}


def total(rows: list[Json]) -> Json:
    out: Json = {k: sum(r[k] for r in rows) for k in rows[0] if k != "split"}
    keys = sorted({k for r in rows for k in r["split"]})
    out["split"] = {k: [sum(r["split"].get(k, [0, 0])[i] for r in rows) for i in (0, 1)] for k in keys}
    return out | {"right_share": share(out["right"], out["asked"]), "valid_share": share(out["valid"], out["asked"])}


def follows(passed: Json, without: float | None, compiled: float | None) -> str:
    """Section 5 of the registration."""
    if without is None or compiled is None:
        return "incomplete"
    if without >= compiled - AS_GOOD:
        return "the study in this form is not registered: the program without a model is as good"
    if not all(passed.values()):
        return "missed: " + ", ".join(k for k, v in passed.items() if not v) + "; a changed format and a new pilot"
    return "the study is registered separately"


def tokens(out: Path) -> Json:
    found: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for path in out.glob("*/calls/*.json"):
        for t in json.loads(path.read_text())["tries"]:
            row = found[path.stem.rpartition("-")[0]]
            row[0] += 1
            row[1] += t["tokens"]
            row[2] += t["input_tokens"]
    rows = {k: dict(zip(("calls", "output", "input"), v, strict=True)) for k, v in sorted(found.items())}
    return rows | {"all": {k: sum(r[k] for r in rows.values()) for k in ("calls", "output", "input")}}


def local(out: Path) -> Json:
    rows = {p.stem: json.loads(p.read_text()) for p in sorted(out.glob("local-*.json"))}
    out = {}
    for k, v in rows.items():
        cpu, wall = (round(sum(r[t] for r in v)) for t in ("cpu_seconds", "seconds"))
        out[k] = {"answers": len(v), "cpu_seconds": cpu, "seconds": wall}
    return out


def main() -> None:
    out = Path(sys.argv[1])
    folders = sorted(p.parent for p in out.glob("*/right.json"))
    clear, arms = {}, {a: {} for a in ARMS}
    for folder in folders:
        business = json.loads((folder / "business.json").read_text())
        rows = json.loads((folder / "right.json").read_text())
        right = {k: v["right"] for k, v in rows.items()}
        messages = business["messages"]
        programs = sum(
            "error" not in rows[m["id"]]["first"] and same(rows[m["id"]]["first"], rows[m["id"]]["second"])
            for m in messages
        )
        kinds = Counter(kind(right[m["id"]]) for m in messages if right[m["id"]])
        clear[folder.name] = {"messages": len(messages), "count": sum(kinds.values()), "programs_agree": programs} | {
            "kinds": dict(kinds),
            "as_intended": sum(bool(right[m["id"]]) and kind(right[m["id"]]) == m["intended"] for m in messages),
        }
        for arm in ARMS:
            path = folder / f"{arm}.json"
            if path.exists():
                arms[arm][folder.name] = count(json.loads(path.read_text()), right, messages)
    sums = {a: total(list(r.values())) for a, r in arms.items() if r}
    all_messages = sum(c["messages"] for c in clear.values())
    part = share(sum(c["count"] for c in clear.values()), all_messages)
    rate = {a: sums[a]["right_share"] if a in sums else None for a in ARMS}
    without, compiled, direct = rate["compiled-without-model"], rate["compiled"], rate["direct"]
    # A program that never came to be: its messages count as errors, but nothing is said about needing a model.
    none = [f"{f.name} {a}" for f in folders for a in ARMS[:2] if not (f / f"{a}.py").read_text().strip()]
    if none:
        without = None
    passed = {
        "P1": len(clear) == 4
        and part >= CLEAR
        and all(c["count"] / c["messages"] >= CLEAR_EACH for c in clear.values()),
        "P2": None
        if none
        else None not in (without, compiled) and without <= MOST_WITHOUT and compiled >= without + BETTER,
        "P3": direct is not None and direct >= SOLVABLE,
        "P4": "compiled" in sums and sums["compiled"]["valid_share"] >= RUNS,
    }
    report = {
        "passed": passed,
        "programs_missing": none,
        "follows": follows(passed, without, compiled),
        "clear_share": part,
        "clear": clear,
        "arms": sums,
        "by_business": arms,
        "tokens": tokens(out),
        "local": local(out),
    }
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
