"""WSP-3: practice tasks, to try the harness, the scan and the prompts. The hidden tasks are made by someone else.

    python experiments/weight_space/studies/wsp3/wsp3_dev.py SEED FOLDER [EACH]

Healthy networks come from the practice generator of WSP-2. Then numbers are changed by chance until the group is as
wanted. EACH tasks per cell; with 8 it is a whole study. The only oddity is a large number."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "wsp2")]
from wsp2_dev import WAYS, one  # noqa: E402
from wsp2_net import relevant  # noqa: E402
from wsp3_net import LAYER, SHAPES, arrays, goal, means, values  # noqa: E402
from wsp3_scan import Whole, scan  # noqa: E402

Row = dict[str, Any]
CELLS = ((1, 1), (2, 1), (2, 3))  # the layer that may be changed, and the most numbers
RARE = 24  # wrong inputs, for half of the faults
CLEAR = 0.4  # so far off is clearly wrong


def odd_as_said(net: dict[str, np.ndarray], kind: str) -> bool:
    """Is there a harmless oddity of this kind?"""
    if kind == "large":
        return any(np.abs(v).max() >= 5 * np.median(np.abs(v[v != 0])) for v in net.values() if (v != 0).any())
    x = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(float)
    h1 = np.maximum(x @ net["W1"].T + net["b1"], 0)
    h2 = np.maximum(h1 @ net["W2"].T + net["b2"], 0)
    layers = ((h1, net["W2"]), (h2, net["W3"]))
    if kind == "dead":
        return any(((h.max(0) <= 1e-9) | (w == 0).all(0)).any() for h, w in layers)
    if kind == "cancel":
        for h, _w in layers:
            live = h[:, h.max(0) > 1e-9]
            unit = live / live.max(0)
            near = np.abs(unit[:, :, None] - unit[:, None, :]).max(0) < 0.01
            if near.sum() > near.shape[0]:
                return True
        return False
    raise ValueError(kind)


def healthy(rng: random.Random, way: str, large: bool) -> Row:
    """A network with both formulas, right within 0.05."""
    while True:
        made = one(rng, way)
        if made is None:
            continue
        task, truth = made
        net = arrays(task["network"])
        if large:
            u, s = rng.randrange(8), rng.choice((5, 8, 10))
            net["W1"][u] *= s
            net["b1"][u] *= s
            net["W2"][:, u] /= s
        q = {
            "network": {k: (np.round(net[k], 3) + 0.0).tolist() for k in SHAPES},
            "should": [truth["old"], truth["protected"]],
        }
        net, want = arrays(q["network"]), goal(q)
        if (net["W1"] == 0).mean() > 0.68 or (net["W2"] == 0).mean() > 0.55 or (net["W3"] == 0).mean() > 0.5:
            continue
        if any(not 2 <= len(relevant(want[:, k] > 0.5)) <= 6 for k in (0, 1)):
            continue
        fits = all(np.abs(v).max() <= 50 for v in net.values()) and all(16 <= want[:, k].sum() <= 240 for k in (0, 1))
        if fits and means(values(net), want, 0.05).all() and odd_as_said(net, "large") == large:
            return q


def spoil(rng: random.Random, net: dict[str, np.ndarray], layer: int, n: int) -> Row:
    """Change n numbers of the layer in place. Returns how to undo it."""
    name, bias = LAYER[layer]
    rows = SHAPES[name][0]
    undo: Row = {}
    if n == 2 and rng.random() < 0.3:  # two numbers exchanged
        a, b = rng.sample([(j, i) for j in range(rows) for i in range(8)], 2)
        undo[name] = [[*a, float(net[name][a])], [*b, float(net[name][b])]]
        net[name][a], net[name][b] = net[name][b], net[name][a]
        return undo
    for j, i in rng.sample([(j, i) for j in range(rows) for i in range(9)], n):
        t, p = (name, (j, i)) if i < 8 else (bias, (j,))
        old = float(net[t][p])
        new = rng.choice(
            (-old, old * 2, old / 2, 0.0) if i < 8 else (-old, old + rng.uniform(0.3, 4), old - rng.uniform(0.3, 4))
        )
        net[t][p] = round(new, 3) + 0.0
        undo.setdefault(t, []).append([*p, old])
    return undo


def wrong(task: Row) -> int:
    return int((np.abs(values(arrays(task["network"])) - goal(task)) > CLEAR).any(1).sum())


def faulty(
    rng: random.Random, q: Row, group: str, layer: int, most: int, other: bool, rare: bool
) -> tuple[Row, Row] | None:
    for _try in range(40):
        net = arrays(q["network"])
        if group == "R":
            undo = spoil(rng, net, layer, 1 if most == 1 else rng.choice((2, 3)))
        elif most == 3:
            undo = spoil(rng, net, 1, rng.choice((1, 2)))
        else:
            undo = spoil(rng, net, 3 - layer if other else layer, 1 if other else 2)
        same_twice = any(v == net[t][tuple(p)] for t, e in undo.items() for *p, v in e)
        task = q | {"network": {k: net[k].tolist() for k in SHAPES}, "layer": layer, "max_changed": most}
        n = wrong(task)
        if same_twice or not 4 <= n <= 128 or (n <= RARE) != rare or any(np.abs(v).max() > 50 for v in net.values()):
            continue
        truth: Row = {"undo": undo}
        if group == "I" and most == 3:
            pair = Whole(task).same()
            if pair is None:
                continue
            truth["same"] = list(pair)
        elif (group, most) != ("R", 1) and scan(task, layer):
            continue
        return task, truth
    return None


def bank(seed: int, each: int) -> tuple[list[Row], list[Row]]:
    rng, pairs = random.Random(seed), []
    for g, group in enumerate("RHI"):
        for c, (layer, most) in enumerate(CELLS):
            for k in range(each):
                way, large, made = WAYS[(k + c) % 3], k % 2 == 0, None
                while made is None:
                    q = healthy(rng, way, large)
                    if group == "H":
                        made = q | {"layer": layer, "max_changed": most}, {"undo": {}}
                    else:
                        made = faulty(
                            rng,
                            q,
                            group,
                            layer,
                            most,
                            k // 2 % 2 == 0,
                            k // 4 % 2 == 0 if each > 4 else k % 2 == g // 2,
                        )
                task, truth = made
                pairs.append(
                    (
                        task,
                        {"group": group, "way": way, "odd": "large" if large else None} | truth | {"why": "practice"},
                    )
                )
    rng.shuffle(pairs)
    ids = [f"t{i + 1:03d}" for i in range(len(pairs))]
    return [{"id": i} | t for i, (t, _t) in zip(ids, pairs)], [{"id": i} | t for i, (_t, t) in zip(ids, pairs)]


if __name__ == "__main__":
    tasks, truth = bank(int(sys.argv[1]), int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    where = Path(sys.argv[2])
    where.mkdir(parents=True, exist_ok=True)
    for name, d in (("tasks", tasks), ("truth", truth)):
        (where / f"{name}.json").write_text(json.dumps({"schema": f"wsp3-{name}/v1", "tasks": d}, indent=1) + "\n")
