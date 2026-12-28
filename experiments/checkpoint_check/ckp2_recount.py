"""CKP-2: second counting program, written from the rules alone (CKP2_REGISTRATION.md and README.md).

    python ckp2_recount.py OUT [RESULT.json] [--hidden]

Reads OUT/raw/*.json.gz, recomputes everything from the loss curves, writes OUT/recount.json and, if a
judged file is given, compares it value by value. Exit code 1: a check is broken or a value differs.
--hidden: departures from the registered size of the hidden run also count as broken.
"""

import gzip
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

DECISION, END, MOST_STEPS, EVERY = 1500, 2500, 5000, 20
SNAPSHOTS = list(range(600, 1501, 100))
FORMS = ["check", "simple-check", "files-only"]
OPPONENTS = ["detectors", "newest", "jump", "best-loss"]
PROGRAMS = FORMS + OPPONENTS
STRENGTHS = ["weak", "middle", "strong"]
TOLERANCE = 1e-6
# Dictionaries whose keys are names of cases, kinds or programs: a surplus key there is a difference.
KEYED_BY_NAME = {
    "healthy",
    "average_lost",
    "kinds",
    "by_family",
    "by_kind",
    "against",
    "saved",
    "rules",
    "families",
    "strengths",
    "plans",
    "unsafe",
}
UNORDERED = {"harmless_kinds", "wrong", "estimates"}


def read_json(path):
    def refuse_constant(text):
        raise ValueError(f"{text} is not strict JSON")

    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        return json.load(file, parse_constant=refuse_constant)


def mean(values):
    values = list(values)
    return sum(map(Fraction, values)) / len(values) if values else None


# ---------------------------------------------------------------- one case, from the loss curves


def steps_needed(curve, target):
    """Executed steps at the first measurement whose last five, all finite, average at most the target."""
    for end in range(5, len(curve) + 1):
        losses = [row[2] for row in curve[end - 5 : end]]
        if None not in losses and mean(losses) <= target:
            return curve[end - 1][0]
    return None


class Case:
    def __init__(self, raw):
        self.raw, self.name, self.kind, self.family = raw, raw["case"], raw["kind"], raw["family"]
        self.number = int(self.name.rsplit("-", 1)[1])
        self.strength = STRENGTHS[self.number % 3]
        self.plan = raw["settings"]["plan"]
        self.clean = raw["newest_clean"]
        self.faulty = self.kind != "healthy"
        self.broken = []
        last_five = [row[2] for row in raw["undisturbed"][-5:]]
        if None in last_five or len(last_five) < 5:
            raise ValueError("the undisturbed run has no finite target")
        self.target = mean(last_five)
        self.needed = steps_needed([row for row in raw["undisturbed"] if row[0] > DECISION], self.target)
        if self.needed is None:
            raise ValueError("the undisturbed run misses its own target after the decision")
        self.limit = MOST_STEPS - self.needed
        self.lost = {}
        for snapshot in SNAPSHOTS:
            if snapshot >= self.clean:
                executed = steps_needed(raw["branches"][str(snapshot)], self.target)
                self.lost[snapshot] = None if executed is None else executed - self.needed
        self.choice = {program: raw["choices"][program]["snapshot"] for program in PROGRAMS}
        self.costs = {snapshot: self.capped(self.price(snapshot)) for snapshot in SNAPSHOTS}
        self.cost = {program: self.costs[self.choice[program]] for program in PROGRAMS}
        self.cost["perfect"] = min(self.costs.values())
        self.check_digests()
        self.check_form()
        self.check_stored()

    def price(self, snapshot):
        """Lost steps of a choice; None = not recovered. Older than the newest clean one: 100 for each."""
        if snapshot >= self.clean:
            return self.lost[snapshot]
        clean = self.lost[self.clean]
        return None if clean is None else clean + self.clean - snapshot

    def capped(self, lost):
        return self.limit if lost is None else min(lost, self.limit)

    def unsafe(self, program):
        snapshot = self.choice[program]
        return snapshot > self.clean and self.costs[snapshot] - self.costs[self.clean] >= 100

    def named_exactly(self):
        return self.raw["choices"]["check"]["notes"].get("before_break") == self.clean

    def estimate(self):
        damage = self.raw["choices"]["check"]["notes"].get("damage") or {}
        measured = self.costs[DECISION] - self.costs[self.clean] + DECISION - self.clean
        return [self.name, damage.get("steps"), measured]

    def demand(self, true, text):
        if not true:
            self.broken.append(f"{self.name}: {text}")

    def check_digests(self):
        before, after = self.raw["undisturbed_digests"], self.raw["digests"]
        expected = {str(snapshot) for snapshot in SNAPSHOTS}
        self.demand(set(before) == expected and set(after) == expected, "snapshots are not the ten expected")
        self.wrong = [
            s
            for s in SNAPSHOTS
            if not before.get(str(s)) or not after.get(str(s)) or (before[str(s)] == after[str(s)]) != (s <= self.clean)
        ]
        self.demand(not self.wrong, f"V1/V5 broken at {self.wrong}")

    def check_form(self):
        raw, begin = self.raw, self.raw["begin"]
        self.demand(self.name == f"{self.kind}-{self.family}-{self.number}", "name does not fit kind and family")
        if self.faulty:
            self.demand(type(begin) is int and 701 <= begin <= 1450, f"fault begins at {begin}")
            older = [s for s in SNAPSHOTS if type(begin) is int and s < begin]
            self.demand(older and self.clean == older[-1], "newest_clean is not the newest one before the fault")
            self.demand(raw["strength"] is not None, "no strength")
        else:
            self.demand(
                begin is None and self.clean == DECISION and raw["strength"] is None, "healthy case with a fault"
            )
        self.demand(type(raw["worlds_drawn"]) is int and raw["worlds_drawn"] >= 1, "worlds_drawn is no count")
        steps = [row[:2] for row in raw["undisturbed"]]
        self.demand(steps == [[n, n] for n in range(EVERY, END + 1, EVERY)], "undisturbed: wrong steps")
        expected = {str(s) for s in SNAPSHOTS if s >= self.clean}
        self.demand(set(raw["branches"]) == expected, "branches do not fit newest_clean")
        self.demand(set(raw["lost"]) == expected, "lost does not fit newest_clean")
        for name, curve in raw["branches"].items():
            expected_steps = [[DECISION + EVERY * i, int(name) + EVERY * i] for i in range(1, len(curve) + 1)]
            self.demand([row[:2] for row in curve] == expected_steps, f"branch {name}: wrong start or steps")
            last = curve[-1][0]
            self.demand(last <= MOST_STEPS, f"branch {name}: more than {MOST_STEPS} steps")
            executed = steps_needed(curve, self.target)
            ended = last >= MOST_STEPS or curve[-1][2] is None if executed is None else executed == last
            self.demand(ended, f"branch {name}: ends at {last}, recovered at {executed}")
        self.demand(self.choice["newest"] == DECISION, "newest does not name the newest snapshot")

    def check_stored(self):
        for snapshot, lost in self.lost.items():
            stored = self.raw["lost"].get(str(snapshot))
            self.demand(stored == lost, f"lost[{snapshot}]: stored {stored}, recounted {lost}")
        for program in PROGRAMS:
            stored, own = self.raw["choices"][program]["lost"], self.price(self.choice[program])
            self.demand(stored == own, f"choices.{program}.lost: stored {stored}, recounted {own}")


# ---------------------------------------------------------------- the test


def wilcoxon(differences):
    """Exact two-sided p over all sign patterns; zeros left out, ties share their average rank."""
    sizes = sorted(abs(d) for d in differences if d != 0)
    # Twice the average rank is a whole number: first place + last place of the tied group.
    double_rank = {size: 2 * sizes.index(size) + sizes.count(size) + 1 for size in sizes}
    plus = sum(double_rank[abs(d)] for d in differences if d > 0)
    minus = sum(double_rank[abs(d)] for d in differences if d < 0)
    patterns = Counter({0: 1})  # rank sum of the positive signs -> number of sign patterns
    for size in sizes:
        patterns.update({total + double_rank[size]: count for total, count in patterns.items()})
    extreme = sum(count for total, count in patterns.items() if min(total, plus + minus - total) <= min(plus, minus))
    return Fraction(extreme, 2 ** len(sizes))


def holm(p_values):
    adjusted, largest = {}, Fraction(0)
    for place, name in enumerate(sorted(p_values, key=p_values.get)):
        adjusted[name] = largest = max(largest, min(Fraction(1), (len(p_values) - place) * p_values[name]))
    return adjusted


def compare_programs(kinds, counted, form, others):
    """For each of the others: what the form saves against it. Holm over all of them."""
    saved = {other: {kind: kinds[kind][other] - kinds[kind][form] for kind in counted} for other in others}
    p = {other: wilcoxon(list(saved[other].values())) for other in others}
    p_holm, result = holm(p), {}
    for other in others:
        average = mean(saved[other].values())
        result[other] = {
            "saved": saved[other],
            "average_saved": average,
            "p": p[other],
            "p_holm": p_holm[other],
            "holds": average is not None and average > 0 and p_holm[other] < Fraction(5, 100),
        }
    return result


def rule_f1(healthy, form):
    by_family = {}
    for family in sorted({case.family for case in healthy}):
        named = [case.choice[form] == DECISION for case in healthy if case.family == family]
        by_family[family] = [sum(named), len(named)]
    newest_named = sum(named for named, _ in by_family.values())
    holds = (
        len(healthy) == 100
        and newest_named >= 95
        and len(by_family) == 3
        and all(named >= 30 for named, _ in by_family.values())
    )
    return {"newest_named": newest_named, "by_family": by_family, "holds": holds}


def rule_f2(kinds, counted, average, form):
    against = compare_programs(kinds, counted, form, OPPONENTS)
    best = room = share = None
    answer = "nothing to win"
    if counted:
        best = min(OPPONENTS, key=average.get)  # a tie: the first in the list
        room = average[best] - average["perfect"]
        share = (average[best] - average[form]) / room if room else None
        if room >= 100:
            won = share >= Fraction(1, 2) and all(one["holds"] for one in against.values())
            answer = "holds" if won else "fails"
    return {"best_opponent": best, "room": room, "share_closed": share, "answer": answer, "against": against}


def rule_f3(faulty, form):
    def shares(attribute):
        names = sorted({getattr(case, attribute) for case in faulty})
        return {name: mean(case.unsafe(form) for case in faulty if getattr(case, attribute) == name) for name in names}

    share, by_family, by_kind = mean(case.unsafe(form) for case in faulty), shares("family"), shares("kind")
    holds = (
        share is not None
        and share <= Fraction(10, 100)
        and all(one <= Fraction(15, 100) for one in by_family.values())
        and all(one <= Fraction(1, 2) for one in by_kind.values())
    )
    return {"unsafe_share": share, "by_family": by_family, "by_kind": by_kind, "holds": holds}


def averages_by(cases, key):
    return {
        name: {
            program: mean(case.cost[program] for case in cases if key(case) == name)
            for program in [*PROGRAMS, "perfect"]
        }
        for name in sorted({*map(key, cases)})
    }


def judge(cases):
    healthy = [case for case in cases if not case.faulty]
    faulty = [case for case in cases if case.faulty]
    kinds = averages_by(faulty, lambda case: case.kind)
    harmless = [kind for kind in kinds if kinds[kind]["newest"] < 50]
    counted = [kind for kind in kinds if kind not in harmless]
    average = {program: mean(kinds[kind][program] for kind in counted) for program in [*PROGRAMS, "perfect"]}
    exact = [case for case in faulty if case.named_exactly()]
    return {
        "healthy": {program: sum(case.choice[program] == DECISION for case in healthy) for program in PROGRAMS},
        "harmless_kinds": harmless,
        "average_lost": average,
        "kinds": kinds,
        "rules": {
            form: {
                "F1": rule_f1(healthy, form),
                "F2": rule_f2(kinds, counted, average, form),
                "F3": rule_f3(faulty, form),
            }
            for form in FORMS
        },
        "F4": compare_programs(kinds, counted, "check", ["simple-check"])["simple-check"],
        "beside": {
            "families": averages_by([case for case in faulty if case.kind in counted], lambda case: case.family),
            "strengths": averages_by(faulty, lambda case: case.strength),
            "plans": averages_by(faulty, lambda case: case.plan),
            "break_named_exactly": [len(exact), len(faulty)],
            "unsafe": {program: sum(case.unsafe(program) for case in faulty) for program in PROGRAMS},
            "estimates": [case.estimate() for case in exact],
            "worlds_drawn": sum(case.raw["worlds_drawn"] for case in cases),
        },
        "wrong": [case.name for case in cases if case.wrong],
    }


# ---------------------------------------------------------------- the set of cases


def check_set(cases):
    """Returns the counts, what is broken in any set, and what departs from the registered hidden run."""
    broken, departures, faulty = [], [], [case for case in cases if case.faulty]
    for seed, count in Counter(case.raw["seed"] for case in cases).items():
        if count > 1:
            broken.append(f"seed {seed} is used by {count} cases")
    sizes = defaultdict(set)
    for case in faulty:
        sizes[case.kind, case.strength].add(case.raw["strength"])
    broken += [
        f"{kind}: more than one value for strength {strength}: {sorted(values)}"
        for (kind, strength), values in sorted(sizes.items())
        if len(values) > 1
    ]
    healthy = Counter(case.family for case in cases if not case.faulty)
    cells = Counter((case.kind, case.family, case.strength) for case in faulty)
    kinds, families = sorted({case.kind for case in faulty}), sorted({case.family for case in cases})
    table = {
        kind: {family: [cells[kind, family, strength] for strength in STRENGTHS] for family in families}
        for kind in kinds
    }
    if sorted(healthy.values()) != [33, 33, 34] or healthy.get("connected") != 34:
        departures.append(f"healthy runs per family {dict(healthy)}, registered 34 connected, 33, 33")
    if len(families) != 3:
        departures.append(f"families {families}, registered three")
    if not 8 <= len(kinds) <= 12:
        departures.append(f"{len(kinds)} kinds, registered 12 (at least 8)")
    departures += [
        f"{kind}, {family}: {row} cases (weak, middle, strong), registered 2 of each"
        for kind in kinds
        for family, row in table[kind].items()
        if row != [2, 2, 2]
    ]
    return {"cases": len(cases), "healthy": dict(healthy), "faulty": table}, broken, departures


# ---------------------------------------------------------------- comparing with the judged file


class Comparison:
    def __init__(self):
        self.compared, self.differences, self.not_compared = 0, [], []

    def compare(self, theirs, own, path=()):
        name, last = ".".join(map(str, path)), path[-1] if path else None
        if isinstance(theirs, dict) and isinstance(own, dict):
            for key in list(theirs) + [key for key in own if key not in theirs]:
                if key not in theirs:
                    self.differences.append(f"{name}.{key}: missing in the judged file".lstrip("."))
                elif key in own:
                    self.compare(theirs[key], own[key], (*path, key))
                elif last in KEYED_BY_NAME:
                    self.differences.append(f"{name}.{key}: only in the judged file")
                else:
                    self.not_compared.append(".".join(map(str, (*path, key))))
        elif isinstance(theirs, list) and isinstance(own, list):
            if last in UNORDERED:
                theirs, own = sorted(theirs, key=json.dumps), sorted(own, key=json.dumps)
            if len(theirs) != len(own):
                self.differences.append(f"{name}: {len(theirs)} entries, recounted {len(own)}: {theirs} / {own}")
            for place, (one, other) in enumerate(zip(theirs, own)):
                self.compare(one, other, (*path, place))
        else:
            self.compared += 1
            both_numbers = {type(theirs), type(own)} <= {int, float}  # true and false are no numbers here
            same = abs(theirs - own) <= TOLERANCE if both_numbers else type(theirs) is type(own) and theirs == own
            if not same:
                self.differences.append(f"{name}: judged {theirs!r}, recounted {own!r}")


def plain(value):
    """Fractions become numbers only here, at the very end."""
    if isinstance(value, dict):
        return {key: plain(one) for key, one in value.items()}
    if isinstance(value, list):
        return [plain(one) for one in value]
    return float(value) if isinstance(value, Fraction) else value


def main(arguments):
    strict = "--hidden" in arguments
    places = [Path(argument) for argument in arguments if argument != "--hidden"]
    if len(places) not in (1, 2):
        sys.exit(__doc__)
    cases, broken = [], []
    for path in sorted((places[0] / "raw").glob("*.json.gz")):
        try:
            case = Case(read_json(path))
        except (LookupError, TypeError, ValueError, AttributeError, OSError, EOFError) as error:
            broken.append(f"{path.name}: left out, cannot be counted: {type(error).__name__}: {error}")
            continue
        case.demand(path.name == f"{case.name}.json.gz", f"is stored in {path.name}")
        broken += case.broken
        cases.append(case)
    if not cases:
        broken.append("no case that can be counted")
    counts, broken_set, departures = check_set(cases)
    broken += broken_set + (departures if strict else [])
    own = plain(judge(cases))
    own["own_checks"] = {
        "counts": counts,
        "broken": broken,
        "departures_from_the_hidden_run": departures,
        "lost": {case.name: {"needed": case.needed, "lost": case.lost} for case in cases},
    }
    with open(places[0] / "recount.json", "w", encoding="utf-8") as file:
        json.dump(own, file, indent=1, allow_nan=False)
    print("\n  BROKEN ".join([f"{len(cases)} cases counted, {len(broken)} checks broken", *broken]))
    print(
        "\n  ".join(
            [
                f"{len(departures)} departures from the registered size of the hidden run "
                f"({'' if strict else 'not '}counted as broken), the first ten:",
                *departures[:10],
            ]
        )
    )
    failed = bool(broken)
    if len(places) == 2:
        result = Comparison()
        result.compare(read_json(places[1]), {key: value for key, value in own.items() if key != "own_checks"})
        print(
            "\n  DIFFERS ".join(
                [f"{result.compared} values compared, {len(result.differences)} differences", *result.differences]
            )
        )
        print("not compared:", ", ".join(result.not_compared) or "nothing left out")
        failed = failed or bool(result.differences) or not result.compared
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
