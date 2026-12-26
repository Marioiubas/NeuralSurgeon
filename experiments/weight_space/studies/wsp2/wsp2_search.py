"""WSP-2: a second ordinary program for the changes, more general than `wsp2_solve.py`. No language model.

    python experiments/weight_space/studies/wsp2/wsp2_search.py tasks.json found.json --seconds 60

It fits the numbers of the second layer to the wanted outputs on all 256 inputs: least squares with damped steps
(Levenberg-Marquardt), from the old network and from many random starts, for one row, two, three or all. Then it takes
back one change after the other, as long as the rest can make up for it. This is optimization with every activation and
every wanted output, so by the table of the plan page it is no direct weight programming. It never sees `truth.json`."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

sys.path[:0] = [str(Path(__file__).parent)]
from wsp2_net import arrays, change, first, lot, means, table, values  # noqa: E402

Row = dict[str, Any]
FIT = 0.2  # of the wanted output, before the numbers are rounded


class Fit:
    def __init__(self, task: Row) -> None:
        net = arrays(task["network"])
        self.task, self.most = task, task["max_changed"]
        self.h = np.concatenate([first(net), np.ones((256, 1))], 1)
        self.old = np.concatenate([net["W2"], net["b2"][:, None]], 1)
        self.w3, self.b3 = net["W3"], net["b3"]
        self.wanted = np.array([table(task["wanted"]), values(net)[:, 1] > 0.5]).T.astype(float)
        self.scale = np.maximum(self.h.max(0), 1e-6)

    def off(self, w: np.ndarray) -> np.ndarray:
        return np.maximum(self.h @ w.T, 0) @ self.w3.T + self.b3 - self.wanted

    def step(self, w: np.ndarray, places: np.ndarray, rounds: int) -> tuple[np.ndarray, float]:
        """Damped least squares over these places. Ends early if every output is near enough."""
        j, i = places // 9, places % 9
        damp, now = 1e-2, self.off(w)
        for _ in range(rounds):
            if np.abs(now).max() <= FIT:
                break
            # Outputs that are near enough pull only a little, so that the others can move.
            pull = np.where(np.abs(now) > FIT / 2, 1.0, 0.3)
            on = (self.h @ w.T > 0)[:, j] * self.h[:, i] / self.scale[i]
            m = np.concatenate([on * self.w3[k, j] * pull[:, k : k + 1] for k in (0, 1)])
            g, r = m.T @ m, m.T @ (now * pull).T.ravel()
            loss = ((now * pull) ** 2).sum()
            for _ in range(6):
                new = w.copy()
                d = np.linalg.solve(g + damp * np.diag(np.diag(g) + 1e-6), r)
                new[j, i] -= d / self.scale[i]
                then = self.off(new)
                if ((then * pull) ** 2).sum() < loss:
                    w, now, damp = new, then, max(damp / 4, 1e-9)
                    break
                damp *= 6
            else:
                break
        return w, float(np.abs(now).max())

    def thin(self, w: np.ndarray, end: float) -> np.ndarray:
        """Take changes back, the least important first, and fit the others again."""
        while time.time() < end:
            places = np.flatnonzero((w != self.old).ravel())
            if len(places) <= 1:
                break
            size = np.abs((w - self.old).ravel()[places]) * self.scale[places % 9]
            for p in places[np.argsort(size)]:
                less = w.copy()
                less.ravel()[p] = self.old.ravel()[p]
                less, left = self.step(less, places[places != p], 15)
                if left <= FIT:
                    w = less
                    break
            else:
                break
        return w

    def patch(self, w: np.ndarray) -> Row | None:
        """In the format of an answer, if it is right as rounded and through the executor."""
        out: dict[str, list[list[Any]]] = {"W2": [], "b2": []}
        for p in np.flatnonzero((w != self.old).ravel()):
            j, i = int(p // 9), int(p % 9)
            v = round(float(w[j, i]), 4)
            out["W2" if i < 8 else "b2"].append([j, i, v] if i < 8 else [j, v])
        found = {k: v for k, v in out.items() if v}
        if not found or sum(map(len, found.values())) > self.most:
            return None
        made = change(self.task, found, "analytical_editor", "wsp2-search")[0]
        return found if means(values(made), self.wanted).all() else None


def search(task: Row, seconds: float) -> Row | None:
    """The first patch within the allowed number of changes, or None when the time is over."""
    fit, end = Fit(task), time.time() + seconds
    rng = np.random.default_rng(int(lot(task["id"] + "search")[:15], 16))
    sets = [np.array(c) for k in (1, 2, 3) for c in itertools.combinations(range(6), k)] + [np.arange(6)]
    # Rows that output 1 does not use are the likelier ones; the others come too, but less often.
    odds = np.array([0.25 ** np.count_nonzero(fit.w3[1, s]) / len(s) for s in sets])
    spread = np.abs(fit.old * fit.scale).max()
    starts = itertools.count()
    while time.time() < end:
        n = next(starts)
        rows = sets[n] if n < len(sets) else sets[rng.choice(len(sets), p=odds / odds.sum())]
        w = fit.old.copy()
        if n >= len(sets):
            near = rng.choice((0.1, 0.3, 1.0))
            w[rows] += near * rng.normal(size=(len(rows), 9)) * spread / fit.scale
        places = (rows[:, None] * 9 + np.arange(9)).ravel()
        w, left = fit.step(w, places, 60)
        if left <= FIT and (found := fit.patch(fit.thin(w, end))):
            return found
    return None


def one(job: tuple[Row, float]) -> tuple[str, Row | None, float]:
    began = time.time()
    return job[0]["id"], search(*job), round(time.time() - began, 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("tasks", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    tasks = [t for t in json.loads(a.tasks.read_text())["tasks"] if t["request"] == "change"]
    with Pool(a.jobs) as pool:
        done = pool.map(one, [(t, a.seconds) for t in tasks], chunksize=1)
    found = {i: {"patch": f, "seconds": s} for i, f, s in done}
    a.out.write_text(json.dumps({"schema": "wsp2-search/v1", "seconds": a.seconds, "tasks": found}, indent=1) + "\n")
    print(f"{sum(f is not None for _, f, _ in done)} of {len(done)} found")


if __name__ == "__main__":
    main()
