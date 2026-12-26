"""WSP-1: the networks, the formulas, the prompts and the reading of answers. Standard library and numpy only."""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

import numpy as np

N = 12
NAMES = ("W1", "b1", "W2", "b2", "W3", "b3")
SIZES = {"small": (8, 6), "large": (24, 16)}  # units of the first and the second hidden layer
NEAR = 0.05
QUERIES = 32
X = ((np.arange(2**N)[:, None] >> np.arange(N)) & 1).astype(float)
Net = dict[str, Any]


def arrays(net: Net) -> dict[str, np.ndarray]:
    a = {k: np.array(net[k], float) for k in NAMES}
    m1, m2 = len(net["b1"]), len(net["b2"])
    shapes = ((m1, N), (m1,), (m2, m1), (m2,), (m2,), ())
    if (m1, m2) not in SIZES.values() or any(
        a[k].shape != s or not np.isfinite(a[k]).all() for k, s in zip(NAMES, shapes)
    ):
        raise ValueError(f"{net.get('id')}: a wrong shape or a number that is not finite")
    return a


def values(net: Net, x: np.ndarray = X) -> np.ndarray:
    a = arrays(net)
    h1 = np.maximum(x @ a["W1"].T + a["b1"], 0)
    return np.maximum(h1 @ a["W2"].T + a["b2"], 0) @ a["W3"] + a["b3"]


def function(net: Net) -> np.ndarray:
    """The truth table; refuses a network that is not near 0 or 1 everywhere."""
    y = values(net)
    if np.minimum(np.abs(y), np.abs(y - 1)).max() > NEAR:
        raise ValueError(f"{net.get('id')}: an output is neither 0 nor 1")
    return y > 0.5


def table(f: Any, depth: int = 0) -> np.ndarray:
    """The truth table of a formula. Raises ValueError for anything that is not one."""
    if not isinstance(f, list) or not f or not isinstance(f[0], str) or depth > 40:
        raise ValueError("not a formula")
    kind, args = f[0], f[1:]
    if kind in ("x", "const"):
        if len(args) != 1 or type(args[0]) is not int or not 0 <= args[0] < (N if kind == "x" else 2):
            raise ValueError(f"{f}")
        return X[:, args[0]] > 0 if kind == "x" else np.full(len(X), bool(args[0]))
    if kind == "atleast":
        if len(args) < 2 or type(args[0]) is not int:
            raise ValueError(f"{f}")
        return np.asarray(sum(table(g, depth + 1).astype(int) for g in args[1:]) >= args[0])
    if kind not in ("not", "and", "or", "xor") or not args or (kind == "not" and len(args) != 1):
        raise ValueError(f"{f}")
    parts = np.array([table(g, depth + 1) for g in args])
    if kind == "not":
        return ~parts[0]
    return parts.all(0) if kind == "and" else parts.any(0) if kind == "or" else parts.sum(0) % 2 == 1


def relevant(t: np.ndarray) -> list[int]:
    p = np.arange(2**N)
    return [i for i in range(N) if (t != t[p ^ (1 << i)]).any()]


def norms(net: Net) -> list[int]:
    """The inputs in the order of the size of their columns in W1, largest first."""
    return [int(i) for i in np.argsort(-np.linalg.norm(arrays(net)["W1"], axis=0), kind="stable")]


def lot(net_id: str) -> str:
    return hashlib.sha256(f"wsp1/{net_id}".encode()).hexdigest()


def shuffled(net: Net) -> Net:
    """Every tensor keeps its numbers, at other places."""
    rng = random.Random(lot(net["id"]))
    out: Net = {"id": net["id"], "b3": net["b3"]}
    for k, v in arrays(net).items():
        if v.shape:
            flat = v.ravel().tolist()
            rng.shuffle(flat)
            out[k] = np.array(flat).reshape(v.shape).tolist()
    return out


# ---------------------------------------------------------------- prompts

# ruff: noqa: E501
TASK = """Below are the weights of a small neural network. It has 12 inputs x0 to x11, each 0 or 1, two hidden layers and one output:

h1 = relu(W1·x + b1)    ({m1} units; row i of W1 holds the weights of unit i for x0 to x11)
h2 = relu(W2·h1 + b2)   ({m2} units; row j of W2 holds the weights of unit j for the {m1} units of h1)
y  = W3·h2 + b3         (one output)

relu(z) = max(z, 0). For every input, y is close to 0 or close to 1. So the network computes a function of the inputs with the values 0 and 1. The function depends on 2 to 5 of the 12 inputs.
"""
ANSWER = """Write the function as a formula of nested lists: ["x", i], ["not", f], ["and", f, ...], ["or", f, ...], ["xor", f, ...] (1 if an odd number of them is 1), ["atleast", k, f, ...] (1 if at least k of them are 1), ["const", 0] or ["const", 1].

End your reply with one JSON object and nothing after it:
{"inputs": [the numbers of the inputs that matter], "formula": your formula, "confidence": 0 to 100}
or, if you cannot tell:
{"unknown": true}"""
ASK = """
You may try the network on inputs before you answer, on at most 32 in all. To do so, end your reply with one JSON object that lists them, each a text of 12 digits, x0 first:
{"try": ["000000000000", "100000000000"]}
You then get the outputs and can go on.
"""


def text(net: Net, without: tuple[str, ...] = ()) -> str:
    def show(v: Any) -> str:
        if isinstance(v, list) and isinstance(v[0], list):
            return "[\n" + ",\n".join("  " + json.dumps(r) for r in v) + "\n]"
        return json.dumps(v)

    return "\n".join(f"{k} = {'(withheld)' if k in without else show(net[k])}" for k in NAMES)


def prompt(arm: str, net: Net) -> str:
    task = TASK.format(m1=len(net["b1"]), m2=len(net["b2"]))
    if arm == "outer":
        note = "\nW2 and b2 are withheld. Say which function is most likely from what is left.\n"
        return f"{task}{note}\n{text(net, ('W2', 'b2'))}\n\n{ANSWER}"
    if arm == "shuffled":
        net = shuffled(net)
    return f"{task}{ASK if arm == 'query' else ''}\n{text(net)}\n\n{ANSWER}"


def last_object(reply: str) -> dict[str, Any] | None:
    """The last JSON object of the reply that has one of the expected keys and lies in no other object."""
    found, at, decoder = None, 0, json.JSONDecoder()
    while (at := reply.find("{", at)) >= 0:
        try:
            d, end = decoder.raw_decode(reply, at)
        except (json.JSONDecodeError, RecursionError):
            at += 1
            continue
        if isinstance(d, dict) and {"formula", "unknown", "try"} & set(d):
            found = d
        at = end
    return found


def tries(d: dict[str, Any]) -> list[str] | None:
    """The inputs that the model wants to try, or None if the request is not as described."""
    t = d.get("try")
    if (
        not isinstance(t, list)
        or not t
        or not all(isinstance(s, str) and len(s) == N and set(s) <= {"0", "1"} for s in t)
    ):
        return None
    return t


def try_out(net: Net, asked: list[str]) -> str:
    x = np.array([[float(c) for c in s] for s in asked])
    return "\n".join(f"{s} -> {int(v > 0.5)}" for s, v in zip(asked, values(net, x)))
