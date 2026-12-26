"""WSP-2: an ordinary program for the same tasks. It may use every activation. No training, no language model.

What output 0 lacks has to come from units that output 1 does not use. For one unit that is least squares with a kink.
For two units the lacking part has to depend on one sum of inputs only; then it is a line with kinks, one for each unit.
The fewest changes are tried first. It gives up on anything else, so a refusal is no proof that there is no solution."""

from __future__ import annotations

import itertools
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), *(str(Path(__file__).parents[2] / d) for d in ("circuit", "program"))]
import wsp_writer  # noqa: E402
from wsp2_net import arrays, change, first, inputs, means, new_network, relevant, table, values  # noqa: E402

Row = dict[str, Any]
CLOSE = 0.02  # of the wanted output, before the numbers are rounded
FAR = (2, 3, 4, 5, 6)


def bend(
    h: np.ndarray, row: np.ndarray, wanted: np.ndarray, near: float, most: int, line: np.ndarray | None = None
) -> np.ndarray | None:
    """The row with the fewest changes so that relu(h · row) = wanted. Zeros that come out positive are pulled down to
    zero. `line` is a known h · row with this result; it is tried too, because pulling down can go wrong."""
    if (wanted < -near).any():
        return None
    positive = wanted > near
    now = h @ row

    def with_places(c: list[int]) -> np.ndarray | None:
        def fit(at: np.ndarray, aim: np.ndarray) -> np.ndarray:
            return np.linalg.lstsq(h[at][:, c], (aim - now)[at], rcond=1e-9)[0] if at.any() else np.zeros(len(c))

        def moved(d: np.ndarray) -> np.ndarray:
            out = row.copy()
            out[c] += d
            return out

        if line is not None and np.abs(h @ (out := moved(fit(np.full(len(h), True), line))) - line).max() <= near:
            return out
        fixed = positive.copy()
        for _ in range(len(h)):
            new = h @ (out := moved(fit(fixed, wanted)))
            if np.abs((new - wanted)[fixed]).max(initial=0) > near:
                return None
            wrong = ~positive & (new > near) & ~fixed
            if not wrong.any():
                return out
            fixed[np.argmax(np.where(wrong, new, -np.inf))] = True
        return None

    if np.abs(np.maximum(now, 0) - wanted).max() <= near:
        return row
    every = [int(i) for i in np.flatnonzero(np.abs(h).max(0) > 1e-9)]
    if with_places(every) is None:
        return None
    for k in range(1, min(most, len(every)) + 1):
        for c in itertools.combinations(every, k):
            if (out := with_places(list(c))) is not None:
                return out
    return None


def directions(used: list[int]) -> np.ndarray:
    """Sums of the used inputs with weights -1, 0, 1, and the same with one larger weight."""
    small = np.array(list(itertools.product((0, 1, -1), repeat=len(used))))
    large = [small]
    for i in range(len(used)):
        for f in FAR:
            big = small[small[:, i] != 0].copy()
            big[:, i] *= f
            large.append(big)
    c = np.concatenate(large)
    c = c[c.any(1)]
    lead = c[np.arange(len(c)), (c != 0).argmax(1)]
    return c[lead > 0]


def two(r: np.ndarray, x: np.ndarray, a: float, b: float) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """What two units with the output weights a and b have to hold before their relu so that the sum is r.
    Only if r is a line with kinks."""
    used = relevant(np.round(r, 3))
    if not 0 < len(used) <= 7:
        return
    for c in directions(used):
        s = (x[:, used] @ c).astype(int)
        s -= s.min()
        count = np.bincount(s)
        there = np.flatnonzero(count)
        mean = np.bincount(s, r)[there] / count[there]
        at = np.searchsorted(there, s)
        if np.abs(mean[at] - r).max() > CLOSE:
            continue
        kinks = [1.0 * sign * (there - k) for sign in (1, -1) for k in range(-1, there[-1] + 2)]
        for p, q in itertools.product(kinks, repeat=2):
            m = np.maximum(np.stack([p, q], 1), 0) * (a, b)
            v = np.linalg.lstsq(m, mean, rcond=1e-9)[0]
            if (v >= -1e-9).all() and np.abs(m @ v - mean).max() <= CLOSE:
                yield (v[0] * p)[at], (v[1] * q)[at]


def answer(rows: dict[int, np.ndarray], old: np.ndarray) -> Row:
    out: dict[str, list[list[Any]]] = {"W2": [], "b2": []}
    for j, row in rows.items():
        new = np.where(np.abs(row - old[j]) > 1e-9, np.round(row, 4), old[j])
        out["W2"] += [[j, i, float(new[i])] for i in range(8) if new[i] != old[j, i]]
        out["b2"] += [[j, float(new[8])]] if new[8] != old[j, 8] else []
    return {k: v for k, v in out.items() if v}


def solve(task: Row) -> Row | None:
    """A patch in the format of an answer, or None."""
    net = arrays(task["network"])
    x, most = inputs(8), task["max_changed"]
    h = np.concatenate([first(net), np.ones((256, 1))], 1)
    old = np.concatenate([net["W2"], net["b2"][:, None]], 1)
    each = np.maximum(h @ old.T, 0) * net["W3"][0]
    wanted = np.array([table(task["wanted"]), values(net)[:, 1] > 0.5]).T.astype(float)
    free = [j for j in range(6) if net["W3"][1, j] == 0 and net["W3"][0, j] != 0]

    def good(rows: dict[int, np.ndarray]) -> Row | None:
        patch = answer(rows, old)
        if patch and sum(map(len, patch.values())) <= most:
            made = change(task, patch, "deterministic_code", "wsp2-solve")[0]
            if means(values(made), wanted).all():
                return patch
        return None

    def lacks(units: tuple[int, ...]) -> np.ndarray:
        return wanted[:, 0] - net["b3"][0] - np.delete(each, units, 1).sum(1)

    for j in free:
        w = net["W3"][0, j]
        row = bend(h, old[j], lacks((j,)) / w, 0.1 / abs(w), most)
        if row is not None and (patch := good({j: row})):
            return patch
    for i, j in itertools.combinations(free, 2):
        a, b = net["W3"][0, i], net["W3"][0, j]
        for p, q in itertools.islice(two(lacks((i, j)), x, a, b), 400):
            row = bend(h, old[i], np.maximum(p, 0), 0.05 / abs(a), most, p)
            other = None if row is None else bend(h, old[j], np.maximum(q, 0), 0.05 / abs(b), most, q)
            if row is not None and other is not None and (patch := good({i: row, j: other})):
                return patch
    return None


def write(task: Row) -> Row | None:
    """Part A, with the program of WSP-0."""
    try:
        net = wsp_writer.write(task)
    except wsp_writer.Refused:
        return None
    new_network(task, d := {k: v.tolist() for k, v in net.items()}, "deterministic_code", "wsp0-writer")
    return d
