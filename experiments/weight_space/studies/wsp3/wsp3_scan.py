"""WSP-3: ordinary programs for the same tasks. No language model.

    python experiments/weight_space/studies/wsp3/wsp3_scan.py tasks.json scan.json --seconds 30

**B-scan** computes all inputs, then decides for every place of the allowed layer whether one new number repairs the
network, for all real values and in exact arithmetic. The numbers have at most three digits, so everything up to the
outputs is a whole number of billionths. So it finds every repair by one number, or proves that there is none. For
three numbers it first looks for two inputs that are the same to layer 2, and then searches by least squares (WSP-2).

**B-odd** changes the number that is farthest from the median of its tensor. It never sees `truth.json`."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from fractions import Fraction as Q
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "wsp2")]
from wsp2_search import FIT, Fit  # noqa: E402
from wsp3_net import LAYER, SHAPES, arrays, change, goal, lot, means, values  # noqa: E402

Row = dict[str, Any]
Span = tuple[Q | None, Q | None]  # from, to; None is without end
Place = tuple[str, int]
KILO = 1000
X = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(np.int64)


class Whole:
    """The network in whole numbers: weights in thousandths, h1 in 10^-3, h2 in 10^-6, y in 10^-9."""

    def __init__(self, task: Row) -> None:
        net = arrays(task["network"])
        self.n = {k: np.rint(v * KILO).astype(np.int64) for k, v in net.items()}
        if any(
            (np.abs(self.n[k] / KILO - net[k]) > 1e-12).any() or np.abs(self.n[k]).max() > 50 * KILO for k in SHAPES
        ):
            raise ValueError("more than three digits, or too large")
        n = self.n
        self.p1 = X @ n["W1"].T + n["b1"]
        self.h1 = np.maximum(self.p1, 0)
        self.p2 = self.h1 @ n["W2"].T + n["b2"] * KILO
        self.y = np.maximum(self.p2, 0) @ n["W3"].T + n["b3"] * KILO**2
        want = goal(task).astype(np.int64) * KILO**3
        self.low, self.high = want - KILO**3 // 4, want + KILO**3 // 4
        self.good = ((self.y >= self.low) & (self.y <= self.high)).all(1)

    def same(self) -> tuple[int, int] | None:
        """Two inputs with the same h1 for which an output has to differ."""
        seen: dict[bytes, int] = {}
        for p in range(256):
            q = seen.setdefault(self.h1[p].tobytes(), p)
            if (self.low[p] != self.low[q]).any():
                return q, p
        return None


def meet(a: list[Span], b: list[Span]) -> list[Span]:
    """What two lists of spans have in common. Both are in order, and the spans of one list only touch."""
    out: list[Span] = []
    for (a0, a1), (b0, b1) in itertools.product(a, b):
        lo = b0 if a0 is None else a0 if b0 is None else max(a0, b0)
        hi = b1 if a1 is None else a1 if b1 is None else min(a1, b1)
        if lo is None or hi is None or lo <= hi:
            if out and lo is not None and out[-1][1] == lo:
                lo = out.pop()[0]
            out.append((lo, hi))
    return out


def within(at0: Q, slope: Q, low: int, high: int) -> Span | None:
    """Where low <= at0 + slope * t <= high."""
    if slope == 0:
        return (None, None) if low <= at0 <= high else None
    a, b = (low - at0) / slope, (high - at0) / slope
    return (a, b) if slope > 0 else (b, a)


def second(w: Whole, j: int, i: int) -> list[Span]:
    """Values for row j of W2, column i (8 is the bias), for which everything is right. In thousandths."""
    n = w.n
    x = w.h1[:, i] if i < 8 else np.full(256, KILO, np.int64)
    rest = w.p2[:, j] - x * (n["W2"][j, i] if i < 8 else n["b2"][j])
    base = w.y - np.maximum(w.p2[:, j], 0)[:, None] * n["W3"][:, j]
    if not w.good[x == 0].all():
        return []
    spans: list[Span] = [(None, None)]
    for p in np.flatnonzero(x):
        r: list[Span] = [(Q(0), None)]  # what relu may give
        for k in (0, 1):
            s = within(Q(int(base[p, k])), Q(int(n["W3"][k, j])), int(w.low[p, k]), int(w.high[p, k]))
            r = meet(r, [s]) if s and r else []
        if not r:
            return []
        lo, hi = r[0]
        a, m = Q(int(rest[p])), Q(int(x[p]))
        spans = meet(spans, [(None if lo == 0 else (lo - a) / m, None if hi is None else (hi - a) / m)])
        if not spans:
            return []
    return spans


def first(w: Whole, j: int, i: int) -> list[Span]:
    """The same for row j of W1. Here an output bends wherever a unit of the second layer switches."""
    n = w.n
    on = X[:, i] == 1 if i < 8 else np.ones(256, bool)
    if not w.good[~on].all():
        return []
    rest1 = w.p1[:, j] - (n["W1"][j, i] if i < 8 else n["b1"][j])
    rest2 = w.p2 - w.h1[:, j][:, None] * n["W2"][:, j]
    slope, out = [int(v) for v in n["W2"][:, j]], n["W3"].tolist()
    b3 = [int(v) * KILO**2 for v in n["b3"]]
    spans: list[Span] = [(None, None)]
    # First the inputs that are wrong now: they rule out most places at once.
    for p in sorted(np.flatnonzero(on), key=lambda p: bool(w.good[p])):
        z = [int(v) for v in rest2[p]]
        bends = sorted({Q(-a, s) for a, s in zip(z, slope) if s and Q(-a, s) > 0})
        right: list[Span] = []
        for lo, hi in zip([Q(0), *bends], [*bends, None]):
            inside = lo + 1 if hi is None else (lo + hi) / 2
            act = [z[m] + slope[m] * inside > 0 for m in range(6)]
            part: list[Span] = [(lo, hi)]
            for k in (0, 1):
                at0 = Q(b3[k] + sum(out[k][m] * z[m] for m in range(6) if act[m]))
                s = within(
                    at0, Q(sum(out[k][m] * slope[m] for m in range(6) if act[m])), int(w.low[p, k]), int(w.high[p, k])
                )
                part = meet(part, [s]) if s and part else []
            for s in part:
                if right and right[-1][1] == s[0]:
                    s = (right.pop()[0], s[1])
                right.append(s)
        a = int(rest1[p])
        here: list[Span] = [(None if lo == 0 else lo - a, None if hi is None else hi - a) for lo, hi in right]
        spans = meet(spans, here)
        if not spans:
            return []
    return spans


def at(layer: int, j: int, i: int) -> Place:
    return (LAYER[layer][0], j * 8 + i) if i < 8 else (LAYER[layer][1], j)


def scan(task: Row, layer: int) -> dict[Place, list[Span]]:
    """Every place of the layer where one new number repairs the network, with all values that do."""
    w = Whole(task)
    solve, rows = (first, 8) if layer == 1 else (second, 6)
    found = {at(layer, j, i): solve(w, j, i) for j in range(rows) for i in range(9)}
    return {p: s for p, s in found.items() if s}


def pick(spans: list[Span]) -> tuple[float, bool]:
    """A number well inside the widest span (in ones, not thousandths), and whether any span is more than a point."""

    def width(s: Span) -> Q:
        return Q(10**9) if s[0] is None or s[1] is None else s[1] - s[0]

    lo, hi = max(spans, key=width)
    mid = Q(0) if lo is None and hi is None else hi - 1000 if lo is None else lo + 1000 if hi is None else (lo + hi) / 2
    for digits in range(3, 12):
        v = round(float(mid / KILO), digits)
        q = Q(str(v)) * KILO
        if (lo is None or lo <= q) and (hi is None or q <= hi):
            return v, width((lo, hi)) > 0
    return float(mid / KILO), width((lo, hi)) > 0


def as_patch(new: dict[Place, float]) -> Row:
    out: Row = {}
    for (name, p), v in sorted(new.items()):
        out.setdefault(name, []).append([*map(int, np.unravel_index(p, SHAPES[name])), v])
    return out


class Fit3(Fit):
    """WSP-2's least squares, for both functions as they should be."""

    def __init__(self, task: Row) -> None:
        super().__init__({**task, "wanted": task["should"][0]})
        self.wanted = goal(task)


def few(task: Row, seconds: float, batch: int = 1500) -> Row | None:
    """At most three new numbers in layer 2. Damped least squares for many choices of places at once: at first all
    pairs and all threes within one row, from the numbers as they are; then other threes and other starts by chance."""
    fit, end = Fit3(task), time.time() + seconds
    rng = np.random.default_rng(int(lot(task["id"] + "few")[:15], 16))
    pairs = [(a, b, b) for a, b in itertools.combinations(range(54), 2)]
    threes = [tuple(9 * j + i for i in c) for j in range(6) for c in itertools.combinations(range(9), 3)]
    begin = rng.permutation(np.array(pairs + threes))
    spread = np.abs(fit.old * fit.scale).max()
    for n in itertools.count():
        if time.time() > end:
            return None
        places, w = begin[n * batch : (n + 1) * batch], np.tile(fit.old, (batch, 1, 1))
        if not len(places):
            places = np.sort(rng.random((batch, 54)).argsort(1)[:, :3], 1)
            places[: batch // 3, 2] = places[: batch // 3, 1]
            j, i = places // 9, places % 9
            new = w[np.arange(batch)[:, None], j, i] + rng.normal(size=(batch, 3)) * spread / fit.scale[i]
            w[np.arange(batch)[:, None], j, i] = new
        w = w[: len(places)]
        for b in _many(fit, w, places, 25):
            if np.abs(w[b]).max() < 1e5 and (found := fit.patch(w[b])):
                return found


def _many(fit: Fit3, w: np.ndarray, places: np.ndarray, rounds: int) -> np.ndarray:
    """Improve all of `w` in place. Returns which are near enough everywhere."""
    row, (j, i) = np.arange(len(w)), (places // 9, places % 9)
    damp, twice = np.full(len(w), 1e-2), places[:, 1] == places[:, 2]
    h, w3 = fit.h, fit.w3

    def off(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = np.einsum("pi,bji->bpj", h, w, optimize=True)
        return z, np.maximum(z, 0) @ w3.T + fit.b3 - fit.wanted

    z, now = off(w)
    for _ in range(rounds):
        pull = np.where(np.abs(now) > FIT / 2, 1.0, 0.3)
        on = np.stack([(z[row, :, j[:, k]] > 0) * (h[:, i[:, k]] / fit.scale[i[:, k]]).T for k in range(3)], 2)
        on[twice, :, 2] = 0
        m = np.concatenate([on * w3[k][j][:, None, :] * pull[:, :, k : k + 1] for k in (0, 1)], 1)
        r = np.concatenate([(now * pull)[:, :, k] for k in (0, 1)], 1)
        g = np.einsum("bpk,bpl->bkl", m, m, optimize=True)
        diagonal = np.einsum("bkk->bk", g) + 1e-6
        g[:, range(3), range(3)] += damp[:, None] * diagonal + 1e-9
        d = np.linalg.solve(g, np.einsum("bpk,bp->bk", m, r, optimize=True)[:, :, None])[:, :, 0]
        new = w.copy()
        for k in range(3):
            new[row, j[:, k], i[:, k]] -= d[:, k] / fit.scale[i[:, k]]
        z2, then = off(new)
        better = ((then * pull) ** 2).sum((1, 2)) < (r**2).sum(1)
        w[better], z[better], now[better] = new[better], z2[better], then[better]
        damp = np.where(better, np.maximum(damp / 4, 1e-9), damp * 6)
    return np.flatnonzero(np.abs(now).max((1, 2)) <= FIT)


def b_scan(task: Row, seconds: float) -> Row:
    """What it says, and whether that is proven."""
    w = Whole(task)
    if w.good.all():
        return {"says": "fine", "proven": True}
    if task["layer"] == 2 and (same := w.same()):
        return {"says": "impossible", "proven": True, "same": list(same)}
    found = scan(task, task["layer"])
    if found:
        (name, p), (v, solid) = max(((k, pick(s)) for k, s in found.items()), key=lambda f: f[1][1])
        return {
            "says": "change",
            "proven": True,
            "patch": as_patch({(name, p): v}),
            "places": len(found),
            "solid": solid,
        }
    if task["max_changed"] == 1:
        return {"says": "impossible", "proven": True}
    patch = few(task, seconds)
    return (
        {"says": "change", "proven": True, "patch": patch, "places": 0}
        if patch
        else {"says": "impossible", "proven": False}
    )


def b_odd(task: Row) -> Row:
    """The number that is farthest from the median of its tensor, measured in median distances, with the best value."""
    net, odd = arrays(task["network"]), []
    for name in LAYER[task["layer"]]:
        v = net[name].ravel()
        d = np.abs(v - np.median(v))
        odd += [(float(x) / max(float(np.median(d)), 1e-9), name, p) for p, x in enumerate(d)]
    _, name, p = max(odd, key=lambda o: (o[0], o[1], -o[2]))
    spans = (first if task["layer"] == 1 else second)(Whole(task), *(divmod(p, 8) if name[0] == "W" else (p, 8)))
    return {"place": [name, p], "patch": as_patch({(name, p): pick(spans)[0]}) if spans else None}


def one(job: tuple[Row, float]) -> tuple[str, Row]:
    task, seconds = job
    began = time.time()
    out = b_scan(task, seconds)
    if out.get("patch"):
        made = change(task, out["patch"], "deterministic_code", "wsp3-scan")[0]
        if not means(values(made), goal(task)).all():
            raise SystemExit(f"{task['id']}: the repair of the scan is not right")
    return task["id"], out | {"seconds": round(time.time() - began, 2), "odd": b_odd(task)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("tasks", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    with Pool(a.jobs) as pool:
        done = pool.map(one, [(t, a.seconds) for t in json.loads(a.tasks.read_text())["tasks"]], chunksize=1)
    a.out.write_text(json.dumps({"schema": "wsp3-scan/v1", "seconds": a.seconds, "tasks": dict(done)}, indent=1) + "\n")
    print(len(done), "tasks,", sum(d["proven"] for _, d in done), "proven")


if __name__ == "__main__":
    main()
