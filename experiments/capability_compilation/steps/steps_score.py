"""Scores the pilot in small steps from the stored answers. Asks no model.

    python steps_score.py OUT > OUT/result.json

What cannot be measured is null, never zero."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "pilot")]
from ncc_business import SIDE, same  # noqa: E402

OLD = HERE.parents[2] / "benchmarks/capability_compilation/pilot"
Json = dict[str, Any]
TRADES, PRACTICE = ("tools", "pool", "bikes", "gardens"), "tools"
READINGS = ("compiled", "compiled-without-model")
ARMS = (*READINGS, "strong-reader", "reference", "direct", "free")
STEPS = {"fields": "1 fields", "rules": "2 rules", "frame": "2b correction", "plan": "3 plan", "part": "4 parts"}
STEPS |= {"strong": "strong-reader", "direct": "direct"}


def load(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def kind(answer: Json) -> str:
    return answer["do"] if answer["do"] in SIDE else "command"


def share(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def count(found: Json, right: Json, messages: list[Json]) -> Json:
    n: Counter[str] = Counter()
    split: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for m in messages:
        if m["id"] not in found:
            continue
        gold, got = right[m["id"]], found[m["id"]]
        good, acts = same(got["answer"], gold), bool(got["answer"]) and kind(got["answer"]) == "command"
        n["asked"] += 1
        n["right"] += good
        n["no_error"] += not got["errors"]
        n["wrong_commands"] += acts and not good
        n["undecided"] += kind(gold) == "not_decided"
        n["acts_on_undecided"] += acts and kind(gold) == "not_decided"
        for key in (f"language {m['language']}", f"answer {kind(gold)}"):
            split[key][0] += good
            split[key][1] += 1
    keys = ("asked", "right", "no_error", "wrong_commands", "undecided", "acts_on_undecided")
    return {k: n[k] for k in keys} | {"split": {k: split[k] for k in sorted(split)}}


def total(rows: list[Json]) -> Json | None:
    if not rows:
        return None
    out: Json = {k: sum(r[k] for r in rows) for k in rows[0] if k != "split"}
    keys = sorted({k for r in rows for k in r["split"]})
    out["split"] = {k: [sum(r["split"].get(k, [0, 0])[i] for r in rows) for i in (0, 1)] for k in keys}
    return out | {"right_share": share(out["right"], out["asked"])}


def part_of(row: Json | None, key: str) -> Fraction | None:
    return Fraction(row[key], row["asked"]) if row and row["asked"] else None


def follows(passed: Json, practised: bool, without: Fraction | None, compiled: Fraction | None) -> str:
    """Section 6 of the registration: the first row that fits."""
    if not practised or not passed["S1"]:
        return "the line ends: it could not compile these tasks in steps either"
    if without is None or compiled is None:
        return "incomplete"
    if without >= compiled - Fraction(5, 100):
        return "no study in this form: the program without a model is as good"
    if not passed["S2"]:
        return "fields or rules are the weak point; P2 decides nothing"
    if not passed["P2"]:
        return "not shown; no study"
    if not passed["P3"]:
        return "too hard or doubtful right answers; no study before that is clear"
    if not passed["S3"] or not passed["P4"]:
        return "interface or limits have to change first"
    return "a study with new businesses is proposed; the owner decides"


def calls(out: Path) -> tuple[Json, list[int]]:
    """Tokens for each step, and how many calls of steps 1 to 4 were made and cut."""
    found: dict[str, Counter[str]] = defaultdict(Counter)
    for path in sorted(out.glob("*/calls/*.json")):
        name = path.stem.removeprefix("r2")
        step = STEPS[name.split("-")[0]]
        if step == "4 parts" and name.endswith("-1"):
            step = "4b corrections"
        arm = next((a for a in reversed(READINGS) if a in name), "")
        for t in json.loads(path.read_text())["tries"]:
            for key in (step, f"{step}, {arm}") if arm else (step,):
                row = found[key]
                row["calls"] += 1
                row[t["status"]] += 1
                row["output"] += t["tokens"]
                row["thinking"] += t.get("thinking", 0)
                row["charged"] += max(t["tokens"], t.get("charged", 0))
                row["input"] += t["input_tokens"]
                row["longest"] = max(row["longest"], t["tokens"])
    compiling = [r for k, r in found.items() if k[0].isdigit() and "," not in k]
    rows = {k: dict(sorted(v.items())) for k, v in sorted(found.items())}
    whole = [r for k, r in found.items() if "," not in k]
    rows["all"] = {k: sum(r[k] for r in whole) for k in ("calls", "output", "charged", "input")}
    return rows, [sum(r["cut"] for r in compiling), sum(r["calls"] for r in compiling)]


def reading(folder: Path, messages: list[Json]) -> Json:
    """Each part against the strong reader's values; nobody knows the right ones for these fields."""
    strong = load(folder / "answers-strong-reader.json") or {}
    out: Json = {}
    for arm in READINGS:
        plan, answers = load(folder / f"{arm}.json"), load(folder / f"answers-{arm}.json")
        rows = []
        for n, p in enumerate(plan["parts"] if plan else []):
            n_values = agree = invalid = asked = errors = 0
            for m in messages if answers else []:
                end = answers[m["id"]]["parts"][n]
                invalid += len(end["invalid"])
                asked += len(end["asked"])
                errors += bool(end["error"])
                truth = (strong.get(m["id"]) or {}).get("fields")
                for f in p["fields"] if truth else []:
                    n_values += 1
                    agree += json.dumps(end["values"][f]) == json.dumps(truth[f])
            versions = [{"runs": v["runs"], "wrong_on_examples": v["wrong"]} for v in p["versions"]]
            row = {"fields": p["fields"], "by": p["by"], "there": bool(p["code"]), "versions": versions}
            if answers:
                row |= {"agree": [agree, n_values], "invalid": invalid, "asked": asked, "errors": errors}
            rows.append(row)
        out[arm] = rows
    return out


def local(out: Path) -> Json:
    rows: Json = {}
    for path in sorted(out.glob("local-*.json")):
        log = json.loads(path.read_text())
        keys = ("cpu_seconds", "seconds")
        rows[path.stem] = {"answers": len(log)} | {k: round(sum(r[k] for r in log)) for k in keys}
    return rows


def score(out: Path) -> Json:
    practised = load(out / "practice.json") or {"complete": False}
    whole, frames, arms = [], [], {a: {} for a in ARMS}
    parts = {}
    for trade in TRADES:
        folder = out / trade
        messages = json.loads((OLD / trade / "business.json").read_text())["messages"]
        right = {k: v["right"] for k, v in json.loads((OLD / trade / "right.json").read_text()).items()}
        frame = load(folder / "frame.json")
        if frame and frame["code"] and frame["frame"]:
            frames.append(trade)
            plans = [load(folder / f"{a}.json") for a in READINGS]
            if all(p and p["parts"] and all(x["code"] for x in p["parts"]) for p in plans):
                whole.append(trade)
        for arm in ARMS:
            found = load(folder / f"answers-{arm}.json")
            if found is not None:
                arms[arm][trade] = count(found, right, messages)
        parts[trade] = reading(folder, messages)
    tokens, (cut, made) = calls(out)

    def over(arm: str, trades: list[str]) -> Json | None:
        return total([arms[arm][t] for t in trades if t in arms[arm]])

    both = {a: over(a, whole) for a in READINGS} if len(whole) >= 3 else dict.fromkeys(READINGS)
    compiled, without = (part_of(both[a], "right") for a in READINGS)
    strong = over("strong-reader", list(TRADES)) if len(frames) == 4 else None
    direct = over("direct", list(TRADES))
    full = 4 * 40
    s2 = part_of(strong, "right") if strong and strong["asked"] == full else None
    p3 = part_of(direct, "right") if direct and direct["asked"] == full else None
    p4 = part_of(both["compiled"], "no_error")
    measured = compiled is not None and without is not None
    passed = {
        "S1": len(whole) >= 3,
        "S2": None if s2 is None else s2 >= Fraction(9, 10),
        "S3": None if not made else Fraction(cut, made) <= Fraction(1, 10),
        "P2": without <= Fraction(3, 4) and compiled - without >= Fraction(1, 10) if measured else None,
        "P3": None if p3 is None else p3 >= Fraction(9, 10),
        "P4": None if p4 is None else p4 >= Fraction(95, 100),
    }
    no_practice = [t for t in TRADES if t != PRACTICE]
    return {
        "practice": practised,
        "passed": passed,
        "follows": follows(passed, practised["complete"], without, compiled),
        "complete": whole,
        "frames": frames,
        "cut_calls_of_the_compiler": [cut, made],
        "criteria_arms": both,
        "arms": {a: over(a, list(TRADES)) for a in ARMS},
        "arms_without_the_practice_business": {a: over(a, no_practice) for a in ARMS},
        "by_business": arms,
        "parts": parts,
        "tokens": tokens,
        "local": local(out),
    }


if __name__ == "__main__":
    print(json.dumps(score(Path(sys.argv[1])), indent=1, ensure_ascii=False))
