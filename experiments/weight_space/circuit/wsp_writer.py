"""WSP-0: an ordinary program that writes and repairs small networks. No training, no language model.

It gets a task as in `TASK_FORMAT.md` and returns the numbers to write, or refuses with a reason. It never sees
`truth.json`.

**Writing.** The inputs are cut into disjoint subcubes. On each, the wanted function must depend only on one sum of
inputs with weights -1, 0 or 1; such a function is a line with kinks, and each kink is one hidden unit. The cut with
the fewest units is found exactly.

**Repairing.** All inputs are tried (at most 256). What is missing in the output is written as a combination of the
hidden units that are there (only `W2` and `b2` change), or one hidden unit is given another role. The smallest
number of changes is tried first."""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Iterator
from typing import Any

import numpy as np
from wsp_tensors import Refused

F32 = np.float32
CRISP = 1 / 1024
NEAR = CRISP / 8
MAX_TRIES = 3_000_000
Net = dict[str, np.ndarray]


def inputs(n: int) -> np.ndarray:
    return ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(F32)


def table(f: Any, x: np.ndarray) -> np.ndarray:
    kind, args = f[0], f[1:]
    if kind == "x":
        return x[:, args[0]] > 0
    if kind == "const":
        return np.full(len(x), bool(args[0]))
    if kind == "atleast":
        return sum(table(g, x).astype(int) for g in args[1:]) >= args[0]
    parts = [table(g, x) for g in args]
    if kind == "not":
        return ~parts[0]
    if kind == "and":
        return functools.reduce(np.logical_and, parts)
    if kind == "or":
        return functools.reduce(np.logical_or, parts)
    if kind == "xor":
        return functools.reduce(np.logical_xor, parts)
    raise Refused("unsupported", f"formula {kind!r}")


def layer(w: np.ndarray, b: np.ndarray, x: np.ndarray) -> np.ndarray:
    """In 32 bits: the products in the order of the index, then the bias."""
    out = np.zeros((len(x), len(w)), F32)
    for i in range(w.shape[1]):
        out = out + w[:, i] * x[:, i : i + 1]
    return out + b


def hidden(net: Net, x: np.ndarray) -> np.ndarray:
    return np.maximum(layer(net["W1"], net["b1"], x), F32(0))


def run(net: Net, x: np.ndarray) -> np.ndarray:
    return layer(net["W2"], net["b2"], hidden(net, x))


def read_network(d: Any) -> Net:
    if not isinstance(d, dict) or set(d) != {"n", "W1", "b1", "W2", "b2"}:
        raise Refused("unsupported", "not the two layers of the format")
    n = d["n"]
    if type(n) is not int or not 2 <= n <= 8:
        raise Refused("unsupported", f"{n!r} inputs")

    def numbers(a: Any, *shape: int | None) -> np.ndarray:
        def check(v: Any, shape: tuple[int | None, ...]) -> Any:
            if not shape:
                try:
                    f = float.fromhex(v) if isinstance(v, str) else math.nan
                except (ValueError, OverflowError):
                    f = math.nan
                if not math.isfinite(f):
                    raise Refused("unsupported", f"{v!r} is not a finite number in hexadecimal form")
                with np.errstate(over="ignore"):
                    if float(F32(f)) != f:
                        raise Refused("unsupported", f"{v!r} is not an exact 32-bit number")
                return f
            if not isinstance(v, list) or not v or (shape[0] is not None and len(v) != shape[0]):
                raise Refused("unsupported", "a layer has a wrong shape")
            return [check(e, shape[1:]) for e in v]

        return np.array(check(a, shape), F32)

    w1 = numbers(d["W1"], None, n)
    b1 = numbers(d["b1"], len(w1))
    w2 = numbers(d["W2"], None, len(w1))
    b2 = numbers(d["b2"], len(w2))
    if len(w1) > 32 or len(w2) > 4:
        raise Refused("unsupported", f"{len(w1)} hidden units and {len(w2)} outputs")
    return {"W1": w1, "b1": b1, "W2": w2, "b2": b2}


def bits(y: np.ndarray) -> np.ndarray | None:
    """What crisp values mean, or None if one of them is not crisp."""
    one = np.abs(y - 1) <= CRISP
    return one if bool((one | (np.abs(y) <= CRISP)).all()) else None


# ---------------------------------------------------------------- writing


Units = dict[tuple[tuple[int, ...], int], int]


def lines(f: np.ndarray, n: int) -> tuple[Units, int]:
    """The cheapest cut: (weights, bias) of each hidden unit with its output weight, all whole numbers, and the
    output bias."""

    @functools.cache
    def weights(k: int) -> tuple[np.ndarray, np.ndarray]:
        c = np.array(list(itertools.product((0, 1, -1), repeat=k))).reshape(3**k, k)
        c = c[np.argsort(np.abs(c).sum(1), kind="stable")]
        return c, c @ inputs(k).astype(int).T

    @functools.cache
    def best(free: tuple[int, ...], fixed: tuple[tuple[int, int], ...]) -> tuple[int, Any]:
        """(units, how) for the subcube in which the inputs of `fixed` have these values."""
        base = sum(v << i for i, v in fixed)
        at = base + inputs(len(free)).astype(int) @ (1 << np.array(free, int)) if free else np.array([base])
        g = f[at].astype(int)
        if g.min() == g.max():
            return (int(g[0] and bool(fixed)), ("line", (0,) * len(free), [int(g[0])]))
        c, s = weights(len(free))
        found: tuple[int, Any] = (10**6, None)
        s = s - s.min(1, keepdims=True)
        width = len(free) + 1
        count, ones = np.zeros((len(c), width), int), np.zeros((len(c), width), int)
        rows = np.repeat(np.arange(len(c)), s.shape[1])
        np.add.at(count, (rows, s.ravel()), 1)
        np.add.at(ones, (rows, s.ravel()), np.tile(g, len(c)))
        for r in np.flatnonzero(((ones == 0) | (ones == count)).all(1)):
            v = [int(a > 0) for a, m in zip(ones[r], count[r]) if m]
            slope = np.diff(v, prepend=v[0])[1:]
            kinks = int(np.count_nonzero(np.diff(slope, prepend=0))) + int(v[0] and bool(fixed))
            if kinks < found[0]:
                found = (kinks, ("line", tuple(c[r].tolist()), v))
        for i in free:
            rest = tuple(j for j in free if j != i)
            sides = [best(rest, tuple(sorted((*fixed, (i, v))))) for v in (0, 1)]
            if (n_units := sides[0][0] + sides[1][0]) < found[0]:
                found = (n_units, ("cut", i))
        return found

    units: Units = {}
    bias = 0

    def add(w: list[int], b: int, out: int) -> None:
        units[tuple(w), b] = units.get((tuple(w), b), 0) + out

    def build(free: tuple[int, ...], fixed: tuple[tuple[int, int], ...]) -> None:
        nonlocal bias
        how = best(free, fixed)[1]
        if how[0] == "cut":
            for v in (0, 1):
                build(tuple(j for j in free if j != how[1]), tuple(sorted((*fixed, (how[1], v)))))
            return
        c, v = how[1], how[2]
        low = sum(min(a, 0) for a in c)
        far = len(v)  # outside of the subcube the unit must stay below zero
        w = [0] * n
        for i, a in zip(free, c):
            w[i] = a
        for i, a in fixed:
            w[i] = far if a else -far
        inside = far * sum(a for _, a in fixed)
        if v[0]:
            if fixed:
                cube = [0] * n
                for i, a in fixed:
                    cube[i] = 1 if a else -1
                add(cube, 1 - sum(a for _, a in fixed), 1)
            else:
                bias += 1
        last = 0
        for k in range(len(v) - 1):
            if (slope := v[k + 1] - v[k]) != last:
                add(w, -low - k - inside, slope - last)
                last = slope

    build(tuple(range(n)), ())
    return {u: o for u, o in units.items() if o}, bias


def write(task: dict[str, Any]) -> Net:
    n, most = task["n"], task["max_hidden"]
    x = inputs(n)
    units: Units = {}
    outs: list[tuple[dict[int, int], int]] = []
    for f in task["wanted"]:
        t = table(f, x)
        options = []
        for turned in (False, True):
            found, bias = lines(t ^ turned, n)
            if turned:
                found, bias = {u: -a for u, a in found.items()}, 1 - bias
            options.append((found, bias))
        found, bias = min(options, key=lambda o: len(o[0]))
        outs.append(({units.setdefault(u, len(units)): a for u, a in found.items()}, bias))
    if len(units) > most:
        raise Refused("not-found", f"{len(units)} hidden units, at most {most}")
    net = {"W1": np.zeros((most, n), F32), "b1": np.zeros(most, F32), "W2": np.zeros((len(outs), most), F32)}
    for (w, b), j in units.items():
        net["W1"][j], net["b1"][j] = w, b
    for k, (at, _) in enumerate(outs):
        for j, a in at.items():
            net["W2"][k, j] = a
    net["b2"] = np.array([b for _, b in outs], F32)
    return net


# ---------------------------------------------------------------- repairing


Change = tuple[tuple[int, ...], np.ndarray]


def small_changes(a: np.ndarray, g: np.ndarray, most: int) -> Iterator[list[Change] | None]:
    """For 1, 2, ... `most` places the d with a·d = g, as near as a crisp output needs. Ends with None if it gave up
    before trying all.

    If it ends without None and gave nothing, there is no such d: every choice leaves more than crisp outputs allow."""
    limit = 1.01 * CRISP * math.sqrt(len(a))
    use = np.flatnonzero(np.linalg.norm(a, axis=0) > 1e-9)
    if not len(use):
        return
    q, r = np.linalg.qr(a[:, use])
    within = q.T @ g
    outside = float(np.linalg.norm(g - q @ within))
    if outside > limit:
        return
    tries = 0
    for k in range(1, min(most, len(use)) + 1):
        tries += math.comb(len(use), k)
        if tries > MAX_TRIES:
            yield None
            return
        found: list[Change] = []
        choices = itertools.combinations(range(len(use)), k)
        while chunk := list(itertools.islice(choices, 20000)):
            c = np.array(chunk)
            m = r[:, c].transpose(1, 0, 2)
            d = np.einsum("pkr,r->pk", np.linalg.pinv(m, rcond=1e-9), within)
            left = np.hypot(np.linalg.norm(np.einsum("prk,pk->pr", m, d) - within, axis=1), outside)
            found += [(tuple(use[c[p]].tolist()), d[p]) for p in np.flatnonzero(left <= limit)]
        if found:
            yield sorted(found, key=lambda s: float(np.linalg.norm(s[1])))


def bend(x1: np.ndarray, row: np.ndarray, wanted: np.ndarray, places: list[int], most: int) -> np.ndarray | None:
    """A changed row so that relu(x1 · row) = wanted. Zeros of `wanted` that come out positive are pulled down to
    zero, step by step."""
    positive = wanted > NEAR
    if (wanted < -NEAR).any():
        return None
    now = x1 @ row
    if np.abs(np.maximum(now, 0) - wanted).max() <= NEAR:
        return row
    for k in range(1, min(most, len(places)) + 1):
        for c in itertools.combinations(places, k):
            fixed = positive.copy()
            for _ in range(len(x1)):
                if fixed.any():
                    d = np.linalg.lstsq(x1[fixed][:, c], (wanted - now)[fixed], rcond=1e-9)[0]
                else:
                    d = np.zeros(k)
                new = now + x1[:, c] @ d
                if np.abs((new - wanted)[fixed]).max(initial=0) > NEAR:
                    break
                wrong = ~positive & (new > NEAR) & ~fixed
                if not wrong.any():
                    out = row.copy()
                    out[list(c)] += d
                    return out
                fixed[np.argmax(np.where(wrong, new, -np.inf))] = True
    return None


def repair(task: dict[str, Any]) -> Net:
    """The whole network after the repair. The caller finds the changed places by comparing."""
    net = read_network(task["network"])
    n, out, most, surface = net["W1"].shape[1], task["output"], task["max_changed"], set(task["surface"])
    x = inputs(n)
    y = run(net, x)
    if bits(y) is None:
        raise Refused("unsupported", "the given network has values that are neither 0 nor 1")
    if not 0 <= out < y.shape[1] or not surface <= set(net):
        raise Refused("unsupported", "an output or a tensor that is not there")
    t = table(task["wanted"], x)

    def good(new: Net) -> bool:
        z = run(new, x)
        others = [k for k in range(y.shape[1]) if k != out]
        now = bits(z[:, out])
        places = sum(int((new[k] != net[k]).sum()) for k in net)
        return (
            now is not None
            and bool((now == t).all())
            and places <= most
            and z[:, others].tobytes() == y[:, others].tobytes()
        )

    if good(net):
        return net
    h = hidden(net, x).astype(float)
    w2 = net["W2"][out].astype(float)
    g = t - (h @ w2 + float(net["b2"][out]))
    every = True

    a = np.concatenate([h if "W2" in surface else 0 * h, np.full((len(x), 1), float("b2" in surface))], 1)
    if surface & {"W2", "b2"}:
        for found in small_changes(a, g, most):
            every = False  # from here on a refusal is no proof
            for places, d in found or []:
                new = {k: v.copy() for k, v in net.items()}
                for j, v in zip(places, d):
                    if j < h.shape[1]:
                        new["W2"][out, j] = F32(w2[j] + v)
                    else:
                        new["b2"][out] = F32(float(net["b2"][out]) + v)
                if good(new):
                    return new
    if surface & {"W1", "b1"}:
        x1 = np.concatenate([x, np.ones((len(x), 1), F32)], 1).astype(float)
        places = [*(range(n) if "W1" in surface else []), *([n] if "b1" in surface else [])]
        others = np.delete(net["W2"], out, 0)
        options = []
        for j in np.flatnonzero((others == 0).all(0)):
            row = np.append(net["W1"][j], net["b1"][j]).astype(float)
            weights = [w2[j]] if w2[j] else []
            if "W2" in surface:
                weights += [v for v in (1.0, -1.0) if v != w2[j]]
            for w in weights:
                new_row = bend(x1, row, (g + w2[j] * h[:, j]) / w, places, most - int(w != w2[j]))
                if new_row is not None:
                    new = {k: v.copy() for k, v in net.items()}
                    new["W1"][j], new["b1"][j], new["W2"][out, j] = new_row[:n], new_row[n], w
                    if good(new):
                        options.append((sum(int((new[k] != net[k]).sum()) for k in net), int(j), new))
        if options:
            return min(options, key=lambda o: o[:2])[2]
        every = False
    if every:
        raise Refused(
            "impossible", f"no {most} changes in {sorted(surface)} give this function: all choices were tried"
        )
    raise Refused("not-found", "this program knows no patch; that is no proof that there is none")
