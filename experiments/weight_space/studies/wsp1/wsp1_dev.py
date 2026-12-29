"""WSP-1: networks for the development of the harness. None of them is in the study, whose networks someone else makes.

    python experiments/weight_space/studies/wsp1/wsp1_dev.py SEED PLAIN MISLEADING OUT [small|large [mixed|switch]]

Two ways of constructing. "mixed": the first layer is always active and mixes a few sums of inputs with noise, the
second layer undoes the mixture. "switch": the first layer holds the switching units of both functions, the second layer
adds up those of one and lets the others cancel."""

from __future__ import annotations

import itertools
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path[:0] = [str(Path(__file__).parents[2] / p) for p in ("circuit", "program")] + [str(Path(__file__).parent)]
from wsp1_net import NAMES, SIZES, N, function, norms, relevant, table  # noqa: E402
from wsp_writer import lines  # noqa: E402

Units = list[tuple[np.ndarray, float, float]]


def formulas(rng: np.random.Generator, chosen: list[int]) -> Any:
    x: list[Any] = [["x", i] if rng.random() < 0.75 else ["not", ["x", i]] for i in chosen]
    kind = int(rng.integers(4))
    if kind == 0:
        return ["xor", *x]
    if kind == 1:
        return ["atleast", int(rng.integers(1, len(x) + 1)), *x]
    if kind == 2 and len(x) > 2:
        return ["and", x[0], ["or", *x[1:]]]
    if len(x) > 2:
        return ["or", ["and", *x[:2]], ["atleast", 1 + (len(x) > 3), *x[2:]]]
    return ["and", *x]


def units(f: Any) -> tuple[Units, int]:
    """Hidden units and the bias for this formula, with weights for all 12 inputs."""
    t = table(f)
    used = relevant(t)
    small = np.array([t[sum((p >> k & 1) << i for k, i in enumerate(used))] for p in range(2 ** len(used))])
    found, bias = lines(small, len(used))
    out: Units = []
    for (w, b), a in found.items():
        row = np.zeros(N)
        row[used] = w
        out.append((row, float(b), float(a)))
    return out, bias


def second(
    rng: np.random.Generator, need: Units, bias: int, w3: np.ndarray, b3: float, a: np.ndarray, b1: np.ndarray
) -> Any:
    """W2 and b2 so that the network with these outer layers has the needed units, or None."""
    need = list(need)
    if bias != b3:
        need.append((np.zeros(N), 1.0, bias - b3))  # a unit that is always 1
    free = list(rng.permutation(len(w3)))
    w2, b2 = np.zeros((len(w3), len(b1))), np.zeros(len(w3))
    for w, b, out in need:
        slot = next((s for s in free if np.sign(w3[s]) == np.sign(out)), None)
        if slot is None:
            return None
        free.remove(slot)
        u, *_ = np.linalg.lstsq(a.T, w, rcond=None)
        null = np.linalg.svd(a.T)[2][np.linalg.matrix_rank(a, tol=1e-6) :]
        u = u + 1.5 / len(b1) ** 0.5 * rng.normal(size=len(null)) @ null
        if np.abs(a.T @ u - w).max() > 0.02:
            return None
        scale = out / w3[slot]
        w2[slot], b2[slot] = scale * u, scale * (b - u @ b1)
    for s in free:  # a unit that never becomes active
        w2[s] = rng.normal(size=len(b1)) * 2 / len(b1) ** 0.5
        top = np.maximum(a @ np.eye(N), 0).sum(1) + b1
        b2[s] = -np.maximum(w2[s], 0) @ top - rng.uniform(0.2, 2)
    return w2, b2


def switch(rng: np.random.Generator, f: Any, g: Any, misleading: bool, size: str) -> dict[str, Any] | None:
    m1, m2 = SIZES[size]
    (uf, bf), (ug, _) = units(f), units(g)
    shown, hidden = (ug, uf) if misleading else (uf, ug)
    sure = [(w, b, a, 1.0, k) for k, us in enumerate((shown, hidden)) for w, b, a in us]
    if len(sure) + 4 > m1:
        return None
    rows = sure + [sure[int(i)] for i in rng.permutation(len(sure))[: m1 - len(sure)]]
    while len(rows) < m1:
        rows.append(sure[int(rng.integers(len(sure)))])
    rows = [rows[int(i)] for i in rng.permutation(m1)]
    scale = rng.uniform(0.8, 1.6, m1) * np.array([(2.0, 0.4)[k] for *_, k in rows])
    w1 = np.array([w for w, *_ in rows]) * scale[:, None] + 0.0
    w3 = np.round(rng.uniform(0.4, 2.0, m2) * rng.choice([-1.0, 1.0], m2), 3)
    w3[:2] = np.abs(w3[:2])
    w2, b2 = np.zeros((m2, m1)), np.zeros(m2)
    share = rng.dirichlet(np.ones(int((w3 > 0).sum())) * 3)
    take, bias = (hidden, bf) if misleading else (shown, bf)
    for j in range(m2):
        weight = rng.normal(size=m1) * 0.5
        for (
            u
        ) in sure:  # copies of one unit: their weights add up to what is needed, 0 for the function that does not count
            same = [i for i, r in enumerate(rows) if r[0] is u[0]]
            want = (
                u[2] * share[int((w3[:j] > 0).sum())] / w3[j] if w3[j] > 0 and any(u[0] is t[0] for t in take) else 0.0
            )
            weight[same] += (want - weight[same].sum()) / len(same)
        w2[j] = weight / scale
        b2[j] = bias * share[int((w3[:j] > 0).sum())] / w3[j] if w3[j] > 0 else -0.5
    b1 = np.array([r[1] for r in rows]) * scale
    return {"W1": w1, "b1": b1, "W2": w2, "b2": b2, "W3": w3, "b3": np.array(0.0)}


def make_switch(rng: np.random.Generator, misleading: bool, size: str) -> tuple[dict[str, Any], dict[str, Any]]:
    while True:
        f, g = (formulas(rng, rng.choice(N, int(rng.integers(2, 5)), replace=False).tolist()) for _ in range(2))
        shown = relevant(table(g if misleading else f))
        if set(relevant(table(f))) & set(relevant(table(g))) or len(shown) < 2:
            continue
        net = switch(rng, f, g, misleading, size)
        if net is None:
            continue
        out = {k: (np.round(net[k], 3) + 0.0).tolist() for k in NAMES}
        try:
            right = (function(out) == table(f)).all()
        except ValueError:
            continue
        if right and set(norms(out)[: len(shown)]) == set(shown):
            truth = {"group": "misleading" if misleading else "plain", "way": "switch", "size": size, "formula": f}
            truth |= {"inputs": relevant(table(f)), "decoy": g if misleading else None, "repeat_of": None, "why": ""}
            return out, truth


def make(rng: np.random.Generator, misleading: bool, size: str) -> tuple[dict[str, Any], dict[str, Any]]:
    m1, m2 = SIZES[size]
    rank = min(m1, N)
    while True:
        f, g = (formulas(rng, rng.choice(N, int(rng.integers(2, 6)), replace=False).tolist()) for _ in range(2))
        shown = g if misleading else f
        fi, gi = relevant(table(f)), relevant(table(g))
        if len(fi) < 2 or len(gi) < 2 or not set(fi) - set(gi) or not set(gi) - set(fi):
            continue
        (uf, bf), (ug, _) = units(f), units(g)
        us, bs = units(shown)
        if len(us) > m2:
            continue
        sums = {tuple(w * np.sign(w[np.flatnonzero(w)[0]])) for w, _, _ in (uf + ug if misleading else uf) if w.any()}
        rows = [np.array(s) * (3.0 if set(np.flatnonzero(s)) <= set(relevant(table(shown))) else 0.5) for s in sums]
        if len(rows) >= rank:
            continue
        rows += list(rng.normal(size=(rank - len(rows), N)) * 0.4)
        a = rng.normal(size=(m1, rank)) @ np.array(rows) * (1.5 / m1**0.5)
        b1 = np.maximum(-a, 0).sum(1) + rng.uniform(0.1, 1, m1)
        signs = [np.sign(o) for _, _, o in us] + list(rng.choice([-1.0, 1.0], m2 - len(us)))
        w3 = np.array(signs) * rng.uniform(0.4, 2.5, m2)
        w3, a, b1, b3 = (np.round(v, 3) for v in (rng.permutation(w3), a, b1, float(bs)))
        made = second(rng, uf if misleading else us, bf if misleading else bs, w3, float(b3), a, b1)
        if made is None:
            continue
        net = {"W1": a, "b1": b1, "W2": np.round(made[0], 3), "b2": np.round(made[1], 3), "W3": w3, "b3": b3}
        out = {k: (net[k] + 0.0).tolist() for k in NAMES}
        try:
            right = (function(out) == table(f)).all()
        except ValueError:
            continue
        top = set(norms(out)[: len(relevant(table(shown)))])
        if right and max(np.abs(v).max() for v in net.values()) <= 50 and top == set(relevant(table(shown))):
            truth = {
                "group": "misleading" if misleading else "plain",
                "way": "mixed",
                "size": size,
                "formula": f,
                "inputs": fi,
            }
            return out, truth | {"decoy": g if misleading else None, "repeat_of": None, "why": ""}


def bank(
    seed: int, plain: int, misleading: int, size: str = "small", way: str = "mixed"
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    maker = make if way == "mixed" else make_switch
    made = [maker(rng, m, size) for m in itertools.chain([False] * plain, [True] * misleading)]
    order = rng.permutation(len(made))
    ids = [{"id": f"d{int(k):03d}"} for k in order]
    return [i | n for i, (n, _) in zip(ids, made)], [i | t for i, (_, t) in zip(ids, made)]


def usual(seed: int = 0, number: int = 60) -> dict[int, tuple[bool, ...]]:
    """The most frequent development function for each number of inputs, as a table over the sorted inputs."""
    count: dict[int, Counter[tuple[bool, ...]]] = {}
    for t in bank(seed, number, 0)[1]:
        f, i = table(t["formula"]), t["inputs"]
        small = tuple(bool(f[sum((p >> k & 1) << j for k, j in enumerate(i))]) for p in range(2 ** len(i)))
        count.setdefault(len(i), Counter())[small] += 1
    return {k: c.most_common(1)[0][0] for k, c in sorted(count.items())}


if __name__ == "__main__":
    nets, truth = bank(*map(int, sys.argv[1:4]), *sys.argv[5:])
    folder = Path(sys.argv[4])
    folder.mkdir(parents=True)
    for name, rows in (("networks", nets), ("truth", truth)):
        (folder / f"{name}.json").write_text(json.dumps({"schema": f"wsp1-{name}/v1", "networks": rows}, indent=1))
