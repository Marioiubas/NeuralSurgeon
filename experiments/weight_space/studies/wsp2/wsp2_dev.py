"""WSP-2: practice tasks, to try the harness, the solver and the prompts. The hidden tasks are made by someone else.

    python experiments/weight_space/studies/wsp2/wsp2_dev.py SEED FOLDER

Both outputs are "if input a, then the shared condition, else a condition of one's own". Each condition is a threshold
of a sum and takes two units. The sums are hidden in the first layer by a whole-number matrix that can be undone."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path[:0] = [str(Path(__file__).parent)]
from wsp2_net import SHAPES, arrays, execute, inputs, listed, means, relevant, table, values  # noqa: E402
from wsp2_solve import solve, write  # noqa: E402

Row = dict[str, Any]
FAR = 4
LENGTHS = {"short": (1, 4), "middle": (5, 10), "long": (11, 20)}
WAYS = ("active", "pairs", "half")


def matrix(rng: random.Random, k: int, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """A whole-number matrix and its inverse."""
    u, back = np.eye(k, dtype=int), np.eye(k, dtype=int)
    for _ in range(steps):
        i, j = rng.sample(range(k), 2)
        s = rng.choice((1, -1))
        u[i] += s * u[j]
        back[:, j] -= s * back[:, i]
    return u, back


def condition(rng: random.Random, a: int, when: int) -> tuple[np.ndarray, int, int, Any]:
    """At least k of some literals, if input a is `when`: the sum over the inputs, its constant, k, the formula."""
    others = [i for i in range(8) if i != a]
    used = sorted(rng.sample(others, rng.choice((2, 3))))
    flip = [rng.random() < 0.4 for _ in used]
    c = np.zeros(8, int)
    for i, f in zip(used, flip):
        c[i] = -1 if f else 1
    c[a] = FAR if when else -FAR
    k = rng.randint(1, len(used))
    parts = [["not", ["x", i]] if f else ["x", i] for i, f in zip(used, flip)]
    f = ["and", ["x", a] if when else ["not", ["x", a]], ["atleast", k, *parts]]
    return c, sum(flip) - (FAR if when else 0), k, f


def one(rng: random.Random, way: str) -> tuple[Row, Row] | None:
    """Three digits only at the end, so the caller has to check everything."""
    x = inputs(8)
    a = rng.randrange(8)
    shared, own, new, other = (condition(rng, a, w) for w in (1, 0, 0, 0))
    if rng.random() < 0.4:  # another threshold of the same sum
        k = rng.choice([k for k in range(1, 4) if k != own[2]])
        new = (own[0], own[1], k, ["and", own[3][1], ["atleast", k, *own[3][2][2:]]])
    sums = [shared, own, new, other]
    dim = {"active": 8, "pairs": 4, "half": 6}[way]
    c = np.array([s[0] for s in sums] + [[rng.choice((-1, 0, 1)) for _ in range(8)] for _ in range(dim - 4)])
    u, back = matrix(rng, dim, rng.choice((4, 8, 12, 16)))
    z = u @ c
    if np.abs(z).max() > 12 or np.abs(back).max() > 8:
        return None
    # Units of the first layer: z + offset, always active, or z once with each sign.
    rows, bias, read, shift = [], [], np.zeros((dim, 8)), np.zeros(dim)
    pairs = {"active": 0, "pairs": 4, "half": 2}[way]
    for d in range(dim):
        for sign in (1, -1) if d < pairs else (1,):
            scale = rng.choice((0.5, 0.8, 1.0, 1.25, 2.0))
            off = 0 if d < pairs else -int((x @ z[d]).min()) + rng.randint(0, 1)
            read[d, len(rows)] = sign / scale
            shift[d] -= off
            rows.append(sign * scale * z[d])
            bias.append(scale * off)

    def units(s: Any) -> list[tuple[np.ndarray, float]]:
        """relu(sum - k + 1) and relu(sum - k), as rows over the first layer."""
        w = back[next(i for i, t in enumerate(sums) if t is s)]
        return [(w @ read, float(w @ shift) + s[1] - s[2] + d) for d in (1, 0)]

    scales = [rng.choice((0.5, 0.8, 1.0, 1.25, 2.0)) for _ in range(6)]
    six = [(w * s, b * s) for (w, b), s in zip(units(shared) + units(own) + units(other), scales)]
    changed = [(w * s, b * s) for (w, b), s in zip(units(new), scales[2:4])]
    w3 = np.array([[1, -1, 1, -1, 0, 0], [1, -1, 0, 0, 1, -1]]) / scales
    p, q = rng.sample(range(8), 8), rng.sample(range(6), 6)
    net = {
        "W1": np.array(rows)[p], "b1": np.array(bias, float)[p], "W2": np.array([w for w, _ in six])[q][:, p],
        "b2": np.array([b for _, b in six])[q], "W3": w3[:, q], "b3": np.zeros(2),
    }  # fmt: skip
    patch: dict[str, list[list[Any]]] = {"W2": [], "b2": []}
    for k, (w, b) in enumerate(changed):
        j = q.index(2 + k)
        w, b = np.round(w[p], 3) + 0.0, round(b, 3) + 0.0
        patch["W2"] += [[j, i, float(w[i])] for i in range(8) if w[i] != round(net["W2"][j, i], 3)]
        patch["b2"] += [[j, b]] if b != round(net["b2"][j], 3) else []
    n = sum(map(len, patch.values()))
    length = next((k for k, (lo, hi) in LENGTHS.items() if lo <= n <= hi), None)
    if length is None:
        return None
    plain = {k: (np.round(net[k], 3) + 0.0).tolist() for k in SHAPES}
    old, wanted, protected = (["or", shared[3], s[3]] for s in (own, new, other))
    task = {"request": "change", "network": plain, "wanted": wanted, "max_changed": n + 2}
    truth = {"part": "B", "length": length, "way": way, "old": old, "protected": protected, "patch": patch}
    return task, truth | {"why": "practice"}


def sound(task: Row, truth: Row) -> bool:
    """The rules for one task that chance can break."""
    net = arrays(task["network"])
    now = np.array([table(truth["old"]), table(truth["protected"])]).T
    then = np.array([table(task["wanted"]), now[:, 1]]).T
    if not means(values(net), now, 0.05).all() or (now[:, 0] != then[:, 0]).sum() < 16:
        return False
    if any(not 2 <= len(relevant(t)) <= 6 for t in (now[:, 0], now[:, 1], then[:, 0])):
        return False
    if (
        any(np.abs(v).max() > 50 for v in net.values())
        or (net["W1"] == 0).mean() > 0.7
        or (net["W2"] == 0).mean() > 0.6
    ):
        return False
    new = listed(truth["patch"])
    if any(abs(v) > 50 for places in new.values() for v in places.values()):
        return False
    if not means(values(execute(net, new, "t", 54, "deterministic_code", "dev")[0]), then, 0.05).all():
        return False
    for name, places in new.items():
        for p in places:
            less = {k: {i: v for i, v in e.items() if (k, i) != (name, p)} for k, e in new.items()}
            if means(values(execute(net, less, "t", 54, "deterministic_code", "dev")[0]), then).all():
                return False
    short = solve({"id": "t"} | task)
    if short and sum(map(len, short.values())) < LENGTHS[truth["length"]][0]:
        return False
    units = {p % 8 for p, v in new.get("W2", {}).items() if v}
    return truth["length"] != "long" or all((net["W1"][i] != 0).sum() >= 6 for i in units)


NEW: list[tuple[str, int, list[Any]]] = [  # part A: family, inputs, outputs
    ("boolean", 4, [["or", ["and", ["x", 0], ["x", 1]], ["and", ["not", ["x", 0]], ["x", 2], ["x", 3]]]]),
    ("sum", 4, [["xor", ["x", 0], ["x", 2]], ["xor", ["x", 1], ["x", 3], ["and", ["x", 0], ["x", 2]]],
                ["or", ["and", ["x", 1], ["x", 3]], ["and", ["x", 0], ["x", 2], ["or", ["x", 1], ["x", 3]]]]]),
    ("machine", 3, [["xor", ["x", 0], ["x", 2]],
                    ["or", ["and", ["x", 1], ["not", ["x", 2]]], ["and", ["x", 0], ["x", 2]]]]),
]  # fmt: skip


def new(family: str, n: int, wanted: list[Any]) -> tuple[Row, Row]:
    """A task of part A with the solution of the program of WSP-0."""
    d = write({"id": "t", "request": "write", "n": n, "wanted": wanted, "max_hidden": 14})
    assert d
    used = [i for i in range(14) if any(r[i] for r in d["W2"])]
    d |= {"W1": [d["W1"][i] for i in used], "b1": [d["b1"][i] for i in used]}
    d["W2"] = [[r[i] for i in used] for r in d["W2"]]
    task = {"request": "write", "n": n, "wanted": wanted, "max_hidden": len(used) + 2}
    return task, {"part": "A", "family": family, "solution": d, "why": "practice"}


def bank(seed: int, each: int) -> tuple[list[Row], list[Row]]:
    """`each` changes of every length and way, and as many copies of the new networks. With 4 it is a whole study."""
    rng = random.Random(seed)
    found: dict[tuple[str, str], list[tuple[Row, Row]]] = {(n, w): [] for n in LENGTHS for w in WAYS}
    while any(len(v) < each for v in found.values()):
        way = rng.choice(WAYS)
        made = one(rng, way)
        if made and len(found[made[1]["length"], way]) < each and sound(*made):
            found[made[1]["length"], way].append(made)
    pairs = [p for v in found.values() for p in v] + [new(*k) for k in NEW for _ in range(each)]
    rng.shuffle(pairs)
    tasks = [{"id": f"t{i + 1:03d}"} | t for i, (t, _) in enumerate(pairs)]
    return tasks, [{"id": f"t{i + 1:03d}"} | t for i, (_, t) in enumerate(pairs)]


if __name__ == "__main__":
    tasks, truth = bank(int(sys.argv[1]), int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    where = Path(sys.argv[2])
    where.mkdir(parents=True, exist_ok=True)
    for name, d in (("tasks", tasks), ("truth", truth)):
        (where / f"{name}.json").write_text(json.dumps({"schema": f"wsp2-{name}/v1", "tasks": d}, indent=1) + "\n")
