"""Second, independent count of the lost steps of ANR-1 (check V5).

Written from the registration alone, without looking at the first program.

    python anr1_recount.py OUT SEED [SEED ...]

Reads OUT/raw/SEED.jsonl.gz, writes OUT/recount.json and compares it with the "lost"
numbers in OUT/names.json and OUT/result.json, where these exist. The exit code is 1 if a
number differs or is missing, or if a raw file is not complete.
"""

import gzip
import json
import sys
from itertools import pairwise
from pathlib import Path

SITUATIONS = ["S1", "S2", "S3", "S4", "S5"]
RESPONSES = [
    "nothing",
    "back",
    "back-far",
    "back-new",
    "restart",
    "lr-cut",
    "reinit",
    "reset",
    "repair",
    "repair-cut",
]
RUNS = 41
RESPONSE_STEP = 985
MISSING = "missing"


def mean(values):
    # Not sum(): since Python 3.12 it corrects rounding errors and is no plain sum.
    total = 0.0
    for value in values:
        total += value
    return total / len(values)


def needed(losses, target):
    """Executed steps at the first five good measurements in a row, None if never."""
    after = [(executed, loss) for executed, _, loss in losses if executed > RESPONSE_STEP]
    for end in range(5, len(after) + 1):
        five = [loss for _, loss in after[end - 5 : end]]
        if None not in five and mean(five) <= target:
            return after[end - 1][0]
    return None


def not_strict(word):
    raise ValueError(f"{word} is not allowed in JSON")


def read_runs(path, seed):
    try:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            runs = [json.loads(line, parse_constant=not_strict) for line in file]
    except (OSError, EOFError, ValueError) as error:
        sys.exit(f"{path}: cannot be read: {error}")
    if len(runs) != RUNS:
        sys.exit(f"{path}: {len(runs)} runs instead of {RUNS}")
    for number, run in enumerate(runs, 1):
        if str(run["seed"]) != seed:
            sys.exit(f"{path}: line {number} belongs to seed {run['seed']}")
        if bool(run["situations"]) != (number > 1):
            sys.exit(f"{path}: line {number}: only the first run may have no situation")
        executed = [row[0] for row in run["losses"]]
        if any(b <= a for a, b in pairwise(executed)):
            sys.exit(f"{path}: line {number}: the executed steps do not grow")
    return runs


def count(path, seed):
    """Lost steps of one seed: {(situation, response): steps or None}."""
    undisturbed, *others = read_runs(path, seed)
    last = undisturbed["losses"][-5:]
    if [row[1] for row in last] != [1920, 1940, 1960, 1980, 2000]:
        sys.exit(f"{path}: the undisturbed run does not end with steps 1920 to 2000")
    if any(row[2] is None for row in last):
        sys.exit(f"{path}: the undisturbed run has no target, a last loss is null")
    target = mean([row[2] for row in last])
    base = needed(undisturbed["losses"], target)

    lost = {}
    for run in others:
        steps = needed(run["losses"], target)
        for situation in run["situations"]:
            key = (situation, run["response"])
            if situation not in SITUATIONS or run["response"] not in RESPONSES:
                sys.exit(f"{path}: unknown combination {key}")
            if key in lost:
                sys.exit(f"{path}: {key} is there twice")
            lost[key] = None if steps is None else steps - base
    gaps = [(s, r) for s in SITUATIONS for r in RESPONSES if (s, r) not in lost]
    if gaps:
        sys.exit(f"{path}: missing: {gaps}")
    return lost


def compare(path, table):
    """Print the differences to another file, return how many there are."""
    other = json.loads(path.read_text(encoding="utf-8")).get("lost", {})
    compared, different = 0, []
    for situation, responses in table.items():
        for response, seeds in responses.items():
            for seed, mine in seeds.items():
                theirs = other.get(situation, {}).get(response, {}).get(seed, MISSING)
                compared += theirs != MISSING
                if theirs != mine:
                    different.append(f"  {situation} {response} {seed}: {mine} here, {theirs} there")
    print(f"{path.name}: {compared} compared, {len(different)} different")
    print("\n".join(different), end="\n" if different else "")
    return len(different)


def main(arguments):
    if len(arguments) < 2:
        sys.exit("usage: python anr1_recount.py OUT SEED [SEED ...]")
    out, seeds = Path(arguments[0]), arguments[1:]
    counts = {seed: count(out / "raw" / f"{seed}.jsonl.gz", seed) for seed in seeds}
    table = {s: {r: {seed: counts[seed][s, r] for seed in counts} for r in RESPONSES} for s in SITUATIONS}
    text = json.dumps({"lost": table}, indent=1, allow_nan=False)
    (out / "recount.json").write_text(text + "\n", encoding="utf-8")

    others = [out / name for name in ("names.json", "result.json") if (out / name).exists()]
    if not others:
        print("nothing to compare with: no names.json, no result.json")
    return 1 if sum(compare(path, table) for path in others) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
