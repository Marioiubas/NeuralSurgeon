"""ANR-2, the second counter (W4 of ANR2_REGISTRATION.md). Written from the registration and the README of the raw files
only, without looking at the first program. Standard library only.

    python anr2_recount.py OUT [RESULT.json]

Reads OUT/raw/{known,healthy,new}/<seed>.jsonl.gz, counts everything again from the raw losses, checks W1, W2 and the
order of the steps, judges D1, D2 and D3 and writes OUT/recount.json. All averages are exact fractions, so ties and
limits do not depend on rounding. Exit code 1 if a check is broken or a number differs."""

import gzip
import json
import math
import sys
import zlib
from collections import defaultdict
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from statistics import median

RESPONSES = ("nothing", "back", "back-far", "back-new", "restart", "lr-cut", "reinit", "reset", "repair", "repair-cut")
SYSTEMS = ("doctor", "simple", "try")
LIMIT = 4000  # steps a run may execute in all
LENGTH = 2000  # steps of the undisturbed run
EVERY = 20  # steps between two measurements
SHOWN = 25  # messages of one sort on the screen; the file has all of them
TOLERANCE = 1e-6


class Report:
    def __init__(self):
        self.broken, self.differences, self.notes = [], [], []
        self.counts = defaultdict(int)

    def check(self, name, good, message):
        self.counts[name] += 1
        if not good:
            self.broken.append(f"{name}: {message}")

    def equal(self, name, mine, stored, where):
        self.counts[name] += 1
        if mine != stored:
            self.differences.append(f"{name}: {where}: counted {mine}, stored {stored}")


# --- lost steps ---


def finite(loss):
    return loss is not None and math.isfinite(loss)


def average5(losses):
    return math.fsum(losses) / 5


def needed(points, start, target):
    """Executed steps at the first measurement that ends five good ones in a row after `start`; None = not recovered."""
    window = []
    for executed, _, loss in points:
        if start < executed <= LIMIT:
            window = [*window[-4:], loss]
            if len(window) == 5 and all(map(finite, window)) and average5(window) <= target:
                return executed
    return None


def minus(a, b):
    return None if a is None else a - b


# --- one file, one case ---


def check_points(points, start, where, report):
    pairs = list(pairwise(points))
    report.check("steps", bool(points), f"{where}: no measurement")
    report.check("steps", all(b[0] > a[0] for a, b in pairs), f"{where}: executed steps do not grow")
    report.check("steps", all(b[1] - a[1] == EVERY for a, b in pairs), f"{where}: model steps do not grow by {EVERY}")
    report.check("steps", all(p[0] > start for p in points), f"{where}: a measurement at or before step {start}")
    report.check("steps", all(p[0] <= LIMIT for p in points), f"{where}: more than {LIMIT} steps executed")


def check_worth(case, calm, back_lost, where, report):
    """W1 and W2. `calm` is the first line of the file: the undisturbed run."""
    held = {int(step): digest for step, digest in case["digests"].items()}
    clean = {int(step): digest for step, digest in calm["digests"].items()}
    newest = max(held)
    report.check("held", len(held) == 3, f"{where}: {len(held)} checkpoints")
    report.check("held", set(held) <= set(clean), f"{where}: no undisturbed digest for one of the steps {sorted(held)}")
    same = {step for step in held if held[step] == clean.get(step)}
    if case["kind"] == "healthy":
        report.check("healthy digests", len(same) == len(held), f"{where}: only {sorted(same)} equal the undisturbed")
        return
    if case["form"] == "late":
        report.check("W2 late", not same, f"{where}: the checkpoints {sorted(same)} equal the undisturbed ones")
        return
    report.check("W2 early", newest in same, f"{where}: the newest checkpoint {newest} is not the undisturbed one")
    if case["of_the_data"]:
        return
    points = case["branches"]["back"]["losses"]
    undisturbed = {step: loss for _, step, loss in calm["undisturbed"]}
    begun = points[0][1] - (points[0][0] - case["R"])
    report.check("W1 start", begun == newest, f"{where}: `back` starts at {begun}, newest checkpoint {newest}")
    other = [step for _, step, loss in points if step <= LENGTH and undisturbed.get(step, "none") != loss]
    report.check("W1 losses", not other, f"{where}: `back` differs from the undisturbed run at {other[:5]}")
    report.check("W1 lost", back_lost == case["R"] - newest, f"{where}: lost {back_lost}, not {case['R'] - newest}")


def count_case(case, calm, target, where, report):
    """{"seed", "kind", "form", "chosen": {system: response}, "value": {way: lost steps, not recovered filled in}}"""
    start, branches, kind = case["R"], case["branches"], case["kind"]
    report.check("case", 900 <= start <= 1200, f"{where}: R = {start}")
    report.check("case", case["seed"] == calm["seed"], f"{where}: the file is of seed {calm['seed']}")
    report.check("case", kind == "healthy" or case["form"] in ("early", "late"), f"{where}: form {case['form']}")
    report.check("case", set(branches) <= set(RESPONSES), f"{where}: unknown responses {sorted(branches)}")
    report.check("case", set(case["lost"]) == set(branches), f"{where}: `lost` and `branches` name other responses")
    calm_need = needed(calm["undisturbed"], start, target)
    if calm_need is None:
        raise ValueError("the undisturbed run does not reach its own target after R")
    need = {}
    for name, branch in branches.items():
        points = branch["losses"]
        check_points(points, start, f"{where} {name}", report)
        need[name] = needed(points, start, target)
        report.equal("lost of responses", minus(need[name], calm_need), case["lost"].get(name), f"{where} {name}")
        if need[name] is None and points and points[-1][0] <= LIMIT - EVERY:
            report.notes.append(f"{where} {name}: not recovered, but it ends at {points[-1][0]} executed steps")
        if need[name] is not None and points[-1][0] != need[name]:
            report.notes.append(f"{where} {name}: goes on after it has recovered at {need[name]}")
    check_worth(case, calm, minus(need.get("back"), calm_need), where, report)
    lost = {name: minus(steps, calm_need) for name, steps in need.items()}
    report.check("choices", set(case["choices"]) == set(SYSTEMS), f"{where}: choices of {sorted(case['choices'])}")
    chosen = {}
    for system, choice in case["choices"].items():
        at, response, tried = f"{where} {system}", choice["response"], choice["tried"] or {}
        report.check("choices", response in RESPONSES and response in branches, f"{at}: {response} was not run")
        report.check("choices", set(tried) <= set(branches), f"{at}: tried {sorted(tried)}, not all of them were run")
        report.check("choices", all(0 <= steps <= 200 for steps in tried.values()), f"{at}: tried {tried}")
        wasted = sum(steps for name, steps in tried.items() if name != response)
        steps = need.get(response)
        total = None if steps is None or steps + wasted > LIMIT else steps + wasted
        chosen[system], lost[system] = response, minus(total, calm_need)
        report.equal("wasted of systems", wasted, choice["wasted"], at)
        report.equal("lost of systems", lost[system], choice["lost"], at)
    missing = [way for way in (*(() if kind == "healthy" else RESPONSES), *SYSTEMS) if way not in lost]
    if missing:
        raise ValueError(f"nothing was run for {missing}")
    value = {way: LIMIT - calm_need if steps is None else steps for way, steps in lost.items()}
    return {"seed": case["seed"], "kind": kind, "form": case["form"], "chosen": chosen, "value": value}


def read_group(folder, calm_of, report):
    group, cases = folder.name, []
    for path in sorted(folder.glob("*.jsonl.gz")):
        name = f"{group}/{path.name.split('.')[0]}"
        try:
            with gzip.open(path, "rt", encoding="utf-8") as file:
                calm, *rest = [json.loads(line) for line in file if line.strip()]
            points = calm["undisturbed"]
            check_points(points, -1, f"{name} undisturbed", report)
            tail = [loss for _, _, loss in points[-5:]]
            if len(tail) < 5 or points[-1][1] != LENGTH or not all(map(finite, tail)):
                raise ValueError(f"the undisturbed run does not end with five finite losses at step {LENGTH}")
        except (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError) as error:
            report.check("file", False, f"{name}: cannot be read: {error!r}")
            continue
        report.check("file", str(calm["seed"]) == path.name.split(".")[0], f"{name}: holds seed {calm['seed']}")
        report.check("file", bool(rest), f"{name}: no case")
        first = calm_of.setdefault(calm["seed"], calm)
        report.check("file", first == calm, f"{name}: another undisturbed run than in the other files of this seed")
        for number, case in enumerate(rest, 2):
            where = f"{name} line {number}"
            try:
                where = f"{name} {case['kind']} {case['form']}"
                healthy = case["kind"] == "healthy"
                report.check("case", healthy == (group == "healthy"), f"{where}: in the wrong folder")
                cases.append(count_case(case, calm, average5(tail), where, report))
            except (KeyError, TypeError, ValueError, AttributeError, IndexError) as error:
                report.check("case", False, f"{where}: cannot be counted: {error!r}")
    seeds_of = defaultdict(list)
    for case in cases:
        seeds_of[case["kind"], case["form"] if group != "healthy" else ""].append(case["seed"])
    every = {case["seed"] for case in cases}
    kinds = {kind for kind, _ in seeds_of}
    for cell in sorted((kind, form) for kind in kinds for form in (("early", "late") if group != "healthy" else ("",))):
        seeds = seeds_of[cell]
        report.check("complete", len(seeds) == len(set(seeds)), f"{group} {' '.join(cell)}: a seed appears twice")
        lacking = sorted(every - set(seeds))
        report.check("complete", not lacking, f"{group} {' '.join(cell)}: seeds {lacking} are missing")
    report.check("complete", bool(cases), f"{group}: no case")
    return cases


# --- judging ---


def mean(values):
    values = list(values)
    return Fraction(sum(values)) / len(values)


def wilcoxon(differences):
    """Exact two-sided p of the signed-rank test: zeros leave, equal sizes share ranks (doubled: whole numbers)."""
    left = sorted((d for d in differences if d), key=abs)
    sizes = [abs(d) for d in left]
    ranks = [2 * sizes.index(size) + sizes.count(size) + 1 for size in sizes]
    ways = [1] + [0] * sum(ranks)
    for rank in ranks:
        for total in range(len(ways) - 1, rank - 1, -1):
            ways[total] += ways[total - rank]
    plus = sum(rank for rank, d in zip(ranks, left) if d > 0)
    return min(Fraction(1), Fraction(2 * min(sum(ways[: plus + 1]), sum(ways[plus:])), 2 ** len(ranks)))


def holm(p_values):
    adjusted, highest = {}, Fraction(0)
    for place, name in enumerate(sorted(p_values, key=p_values.get)):
        highest = max(highest, min(Fraction(1), (len(p_values) - place) * p_values[name]))
        adjusted[name] = highest
    return adjusted


def judge(cases, report, group):
    cells = defaultdict(list)
    for case in cases:
        cells[case["kind"], case["form"]].append(case["value"])
    ways = (*RESPONSES, *SYSTEMS)
    forms, by_kind = {}, defaultdict(list)
    for (kind, form), values in sorted(cells.items()):
        harm = median(value["nothing"] for value in values)
        row = {way: mean(value[way] for value in values) for way in ways}
        row["perfect"] = min(row[way] for way in RESPONSES)
        forms[f"{kind} {form}"] = {"median_lost_of_nothing": harm, "counts": harm >= 100, "average_lost": row}
        if harm >= 100:
            by_kind[kind].append(row)
    result = {"forms": forms, "harmless": [name for name, form in forms.items() if not form["counts"]]}
    result["seeds"] = sorted({case["seed"] for case in cases})
    if not by_kind:
        report.check("judge", False, f"{group}: no form in which `nothing` does harm")
        return result
    kinds = {kind: {way: mean(row[way] for row in rows) for way in rows[0]} for kind, rows in by_kind.items()}
    average = {way: mean(kind[way] for kind in kinds.values()) for way in (*ways, "perfect")}
    best = min(RESPONSES, key=average.get)
    equals = [way for way in RESPONSES if average[way] == average[best]]
    if len(equals) > 1:
        report.notes.append(f"{group}: several best single responses: {equals}; {best} is used")
    opponents = {"best_single": best, "simple": "simple", "try": "try"}
    p = {name: wilcoxon([kind[way] - kind["doctor"] for kind in kinds.values()]) for name, way in opponents.items()}
    p_holm = holm(p)
    against = {}
    for name, way in opponents.items():
        saved = average[way] - average["doctor"]
        holds = saved >= 100 and p_holm[name] < Fraction(5, 100)
        against[name] = {"average_saved": saved, "p": p[name], "p_holm": p_holm[name], "holds": holds}
    worse = {name: kind["doctor"] - min(kind[way] for way in opponents.values()) for name, kind in kinds.items()}
    right = sum(steps <= 50 for steps in worse.values())
    best_opponent = min(average[way] for way in opponents.values())
    gap = best_opponent - average["perfect"]
    return {
        **result,
        "kinds": kinds,
        "best_single": best,
        "average_lost": average,
        "D2": {"against": against, "holds": all(one["holds"] for one in against.values())},
        "D3": {"right": right, "of": len(kinds), "holds": 4 * right >= 3 * len(kinds), "worse_by": worse},
        "share_of_the_gap_closed": (best_opponent - average["doctor"]) / gap if gap else None,
    }


def judge_healthy(cases):
    systems = {}
    for system in SYSTEMS if cases else ():
        nothing = sum(case["chosen"][system] == "nothing" for case in cases)
        systems[system] = {"nothing": nothing, "average_lost": mean(case["value"][system] for case in cases)}
    return {"cases": len(cases), "systems": systems}


def choices(cases):
    table = defaultdict(lambda: defaultdict(int))
    for case in cases:
        for system, response in case["chosen"].items():
            table[f"{case['kind']} {case['form'] or ''}".strip() + f" {system}"][response] += 1
    return table


# --- comparison with the first program ---


def spelled(name):
    """`best single response`, `best_single` and `best-single` are the same way."""
    return name.lower().replace("_", "-").replace(" ", "-").removesuffix("-response")


def look(tree, *path):
    for key in path:
        found = {spelled(name): value for name, value in tree.items()} if isinstance(tree, dict) else {}
        if spelled(key) not in found:
            return "missing"
        tree = found[spelled(key)]
    return tree


def compare(mine, theirs, report):
    paths = [("D1",), ("D2",), ("D3",), *(("healthy", "systems", "doctor", key) for key in ("nothing", "average_lost"))]
    for group in ("known", "new"):
        if group not in mine:
            if look(theirs, group) not in ("missing", None):
                report.differences.append(f"result: {group}: judged there, but there are no raw files")
            continue
        paths += [(group, "best_single"), (group, "share_of_the_gap_closed")]
        paths += [(group, "average_lost", way) for way in (*RESPONSES, *SYSTEMS)]
        numbers = ("average_saved", "p", "p_holm", "holds")
        paths += [(group, "D2", "against", name, key) for name in ("best_single", "simple", "try") for key in numbers]
        paths += [(group, "D3", key) for key in ("right", "of", "holds")]
        for section in (("average_lost",), ("D2", "against")):
            there, here = look(theirs, group, *section), look(mine, group, *section)
            unknown = set(map(spelled, there)) - set(map(spelled, here)) if isinstance(there, dict) else set()
            if unknown:
                report.differences.append(f"result: {group} {' '.join(section)}: only there: {sorted(unknown)}")
        if look(theirs, group, "average_lost", "perfect") != "missing":
            paths.append((group, "average_lost", "perfect"))
    for path in paths:
        here, there = look(mine, *path), look(theirs, *path)
        report.counts["compared with the result"] += 1
        numbers = [isinstance(x, (int, float)) and not isinstance(x, bool) for x in (here, there)]
        if here is None and len(path) == 1 and there in ("missing", None, False):
            report.notes.append(f"result: {path[0]}: not judged here (no raw files), there: {there}")
        elif not (abs(here - there) <= TOLERANCE if all(numbers) else type(here) is type(there) and here == there):
            report.differences.append(f"result: {' '.join(path)}: counted {here}, there {there}")


# --- output ---


def plain(value):
    if isinstance(value, dict):
        return {str(key): plain(one) for key, one in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(one) for one in value]
    return float(value) if isinstance(value, Fraction) else value


def show(result, report):
    print("Checks (number made):", ", ".join(f"{name} {count}" for name, count in sorted(report.counts.items())))
    healthy = result["healthy"]
    print(f"\nHealthy: {healthy['cases']} cases")
    for system, one in healthy["systems"].items():
        print(f"  {system:7} `nothing` {one['nothing']} times, {one['average_lost']:.1f} steps lost on average")
    for group in ("known", "new"):
        one = result.get(group)
        if one is None:
            continue
        size = f"{len(one['forms'])} forms, {len(one['seeds'])} seeds"
        print(f"\n{group}: {size}; harmless forms: {', '.join(one['harmless']) or 'none'}")
        if "kinds" not in one:
            continue
        ways = (*SYSTEMS, one["best_single"], "perfect")
        print("  lost steps  " + "".join(f"{way:>11}" for way in ways))
        for kind, row in [*one["kinds"].items(), ("average", one["average_lost"])]:
            print(f"  {kind[:12]:12}" + "".join(f"{row[way]:11.1f}" for way in ways))
        print("  all responses: " + ", ".join(f"{way} {one['average_lost'][way]:.1f}" for way in RESPONSES))
        for name, row in one["D2"]["against"].items():
            numbers = f"saved {row['average_saved']:.1f}, p {row['p']:.5f}, Holm {row['p_holm']:.5f}"
            print(f"  D2 against {name}: {numbers}: {'holds' if row['holds'] else 'does not hold'}")
        d3, share = one["D3"], one["share_of_the_gap_closed"]
        print(f"  D3: right on {d3['right']} of {d3['of']} kinds: {'holds' if d3['holds'] else 'does not hold'}")
        print(f"  share of the gap closed: {'no gap' if share is None else f'{share:.3f}'}")
    words = {True: "holds", False: "does not hold", None: "not judged"}
    print("\n" + ", ".join(f"{name} {words[result[name]]}" for name in ("D1", "D2", "D3")))
    for title, lines in (
        ("Broken checks", report.broken),
        ("Differences", report.differences),
        ("Notes", report.notes),
    ):
        print(f"\n{title}: {len(lines)}")
        for line in lines[:SHOWN]:
            print("  " + line)
        if len(lines) > SHOWN:
            print(f"  ... and {len(lines) - SHOWN} more in recount.json")


def main(arguments):
    if len(arguments) not in (1, 2):
        print(__doc__)
        return 2
    out, report, calm_of = Path(arguments[0]), Report(), {}
    cases = {name: read_group(out / "raw" / name, calm_of, report) for name in ("known", "healthy")}
    if (out / "raw" / "new").is_dir():
        cases["new"] = read_group(out / "raw" / "new", calm_of, report)
    healthy = judge_healthy(cases["healthy"])
    result = {"healthy": healthy, "D1": None, "D2": None, "D3": None}
    if healthy["cases"]:
        doctor = healthy["systems"]["doctor"]
        result["D1"] = healthy["cases"] == 100 and doctor["nothing"] >= 90 and doctor["average_lost"] <= 20
        if healthy["cases"] != 100:
            report.notes.append(f"D1 needs exactly 100 healthy cases, there are {healthy['cases']}: it does not hold")
    for group in ("known", "new"):
        if cases.get(group):
            result[group] = judge(cases[group], report, group)
    if "new" in result:
        result["D2"], result["D3"] = (result["new"].get(name, {}).get("holds", False) for name in ("D2", "D3"))
    result["choices"] = {group: choices(some) for group, some in cases.items()}
    result = plain(result)
    if len(arguments) == 2:
        compare(result, json.loads(Path(arguments[1]).read_text(encoding="utf-8")), report)
    show(result, report)
    result["checks"] = dict(report.counts)
    result["broken"], result["differences"], result["notes"] = report.broken, report.differences, report.notes
    text = json.dumps(result, indent=1, sort_keys=True, allow_nan=False, ensure_ascii=False)
    (out / "recount.json").write_text(text + "\n", encoding="utf-8")
    return 1 if report.broken or report.differences else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
