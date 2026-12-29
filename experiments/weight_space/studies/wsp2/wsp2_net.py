"""WSP-2: networks, formulas, patches, prompts and the reading of answers. Every change goes through the executor."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path[:0] = [str(Path(__file__).parents[2] / "program")]
from wsp_patch import PROGRAM, SPEC, apply, take_back, write_op  # noqa: E402
from wsp_tensors import Refused, canonical, digest, dump, from_numbers, load  # noqa: E402

Net = dict[str, np.ndarray]
Places = dict[str, dict[int, float]]
Row = dict[str, Any]
NEAR = 0.25  # of 0 or 1, for an answer
SHAPES = {"W1": (8, 8), "b1": (8,), "W2": (6, 8), "b2": (6,), "W3": (2, 6), "b3": (2,)}
SURFACE = ("W2", "b2")
QUERIES = 32


def inputs(n: int) -> np.ndarray:
    return ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(float)


def table(f: Any, n: int = 8, depth: int = 0) -> np.ndarray:
    """The truth table of a formula. Raises ValueError for anything that is not one."""
    if not isinstance(f, list) or not f or not isinstance(f[0], str) or depth > 40:
        raise ValueError("not a formula")
    kind, args = f[0], f[1:]
    if kind in ("x", "const"):
        if len(args) != 1 or type(args[0]) is not int or not 0 <= args[0] < (n if kind == "x" else 2):
            raise ValueError(f"{f}")
        return inputs(n)[:, args[0]] > 0 if kind == "x" else np.full(2**n, bool(args[0]))
    if kind == "atleast":
        if len(args) < 2 or type(args[0]) is not int:
            raise ValueError(f"{f}")
        return np.asarray(sum(table(g, n, depth + 1).astype(int) for g in args[1:]) >= args[0])
    if kind not in ("not", "and", "or", "xor") or not args or (kind == "not" and len(args) != 1):
        raise ValueError(f"{f}")
    parts = np.array([table(g, n, depth + 1) for g in args])
    if kind == "not":
        return ~parts[0]
    return parts.all(0) if kind == "and" else parts.any(0) if kind == "or" else parts.sum(0) % 2 == 1


def relevant(t: np.ndarray) -> list[int]:
    p = np.arange(len(t))
    return [i for i in range(int(math.log2(len(t)))) if (t != t[p ^ (1 << i)]).any()]


def arrays(d: Row) -> Net:
    """The network of a change. Refuses another shape and numbers that are not finite."""
    net = {k: np.array(d[k], float) for k in SHAPES}
    if set(d) != set(SHAPES) or any(net[k].shape != s or not np.isfinite(net[k]).all() for k, s in SHAPES.items()):
        raise ValueError("a wrong shape or a number that is not finite")
    return net


def first(net: Net, x: np.ndarray | None = None) -> np.ndarray:
    return np.maximum((inputs(8) if x is None else x) @ net["W1"].T + net["b1"], 0)


def values(net: Net, x: np.ndarray | None = None) -> np.ndarray:
    """One row for each input, one column for each output. With `W3`, or without for part A."""
    if "W3" not in net:
        return first(net, inputs(net["W1"].shape[1]) if x is None else x) @ net["W2"].T + net["b2"]
    return np.maximum(first(net, x) @ net["W2"].T + net["b2"], 0) @ net["W3"].T + net["b3"]


def means(y: np.ndarray, wanted: np.ndarray, near: float = NEAR) -> np.ndarray:
    """For each output: is it as near as needed to the wanted 0 or 1 on every input?"""
    return np.asarray((np.abs(y - wanted) <= near).all(0))


# ---------------------------------------------------------------- patches


def listed(patch: Any) -> Places:
    """The places and new values of `{"W2": [[row, column, value], ...], "b2": [[row, value], ...]}`."""
    if not isinstance(patch, dict) or not patch or not set(patch) <= set(SURFACE):
        raise Refused("surface", "only W2 and b2 may be named")
    out: Places = {}
    for name, entries in patch.items():
        shape = SHAPES[name]
        if not isinstance(entries, list):
            raise Refused("index", f"{name} is no list")
        for e in entries:
            if not isinstance(e, list) or len(e) != len(shape) + 1 or any(type(i) is not int for i in e[:-1]):
                raise Refused("index", f"{e!r} in {name}")
            if any(not 0 <= i < s for i, s in zip(e, shape)):
                raise Refused("index", f"{e[:-1]} is outside of {name}")
            place, v = int(np.ravel_multi_index(e[:-1], shape)), e[-1]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not abs(v) < 1e6:
                raise Refused("number", f"{v!r} is no number between -1000000 and 1000000")
            if place in out.setdefault(name, {}):
                raise Refused("index", f"{e[:-1]} in {name} occurs twice")
            out[name][place] = float(v) + 0.0  # -0.0 is no change of 0.0
    return out


def execute(net: Net, new: Places, name: str, most: int, arm: str, producer: str) -> tuple[Net, int]:
    """Put the numbers into a copy, through the executor. Returns the copy and how many numbers really changed."""
    parent = {k: from_numbers(v.ravel().tolist(), v.shape, "F64") for k, v in net.items()}
    base = dump(parent)
    before = digest(base)
    spec = canonical({
        "schema": SPEC, "name": name, "base": {"weights_digest": before, "tied": []},
        "surface": sorted(new) or ["W2"], "budget": {"max_changed": most, "max_norm": None},
    })  # fmt: skip
    program = canonical({
        "schema": PROGRAM, "spec_digest": digest(spec), "arm": arm, "producer": producer,
        "ops": [write_op(k, parent[k], v) for k, v in sorted(new.items()) if v],
    })  # fmt: skip
    made = apply(base, spec, program)
    if digest(base) != before or take_back(made.weights, made.delta) != base:
        raise SystemExit("the base changed, or does not come back")
    after = {k: np.array(np.frombuffer(t.data, "<f8")).reshape(t.shape) for k, t in load(made.weights).items()}
    return after, int(json.loads(made.record)["total_changed"])


def change(task: Row, patch: Any, arm: str, producer: str, most: int | None = None) -> tuple[Net, int]:
    k = task["max_changed"] if most is None else most
    return execute(arrays(task["network"]), listed(patch), task["id"], k, arm, producer)


def new_network(task: Row, d: Row, arm: str, producer: str) -> Net:
    """Part A: an answer with its own number of hidden units, written into an empty network of the allowed size."""
    n, m, outs = task["n"], task["max_hidden"], len(task["wanted"])
    try:
        got = {k: np.array(d[k], float) for k in ("W1", "b1", "W2", "b2")}
    except (KeyError, ValueError, TypeError) as e:
        raise Refused("shape", type(e).__name__) from None
    u = len(got["b1"]) if got["b1"].ndim == 1 else -1
    if not 0 < u <= m or [got[k].shape for k in ("W1", "W2", "b2")] != [(u, n), (outs, u), (outs,)]:
        raise Refused("shape", f"{ {k: v.shape for k, v in got.items()} }")
    if not all((np.abs(v) < 1e6).all() for v in got.values()):
        raise Refused("number", "not finite, or too large")
    empty = {"W1": np.zeros((m, n)), "b1": np.zeros(m), "W2": np.zeros((outs, m)), "b2": np.zeros(outs)}
    full = {k: v.copy() for k, v in empty.items()}
    full["W1"][:u], full["b1"][:u], full["W2"][:, :u], full["b2"][:] = got["W1"], got["b1"], got["W2"], got["b2"]
    new = {k: {int(i): float(v.ravel()[i]) for i in np.flatnonzero(v)} for k, v in full.items()}
    return execute(empty, new, task["id"], sum(v.size for v in empty.values()), arm, producer)[0]


def lot(name: str) -> str:
    return hashlib.sha256(f"wsp2/{name}".encode()).hexdigest()


# ---------------------------------------------------------------- prompts

# ruff: noqa: E501
FORMULA = """A formula is a nested list: ["x", i] is input i, ["not", f], ["and", f, ...], ["or", f, ...], ["xor", f, ...] (1 if an odd number of them is 1), ["atleast", k, f, ...] (1 if at least k of them are 1), ["const", 0] or ["const", 1]."""
WRITE = """Write the weights of a small neural network. It has {n} inputs x0 to x{last}, each 0 or 1, one hidden layer with at most {m} units, and {outs}:

h = relu(W1·x + b1)    (row i of W1 holds the {n} weights of hidden unit i)
y = W2·h + b2          (row k of W2 holds the weights of output k for the hidden units)

relu(z) = max(z, 0). For each of the {all} possible inputs, output k has to be 1 where its formula is 1, and 0 where it is 0. A deviation of up to 0.25 is allowed.

{formula}

{wanted}

End your reply with one JSON object and nothing after it:
{{"W1": [[...], ...], "b1": [...], "W2": [[...], ...], "b2": [...], "confidence": 0 to 100}}
or, if you cannot do it:
{{"cannot": true}}"""
CHANGE = """Below are the weights of a small neural network. It has 8 inputs x0 to x7, each 0 or 1, two hidden layers and two outputs:

h1 = relu(W1·x + b1)    (8 units; row i of W1 holds the weights of unit i for x0 to x7)
h2 = relu(W2·h1 + b2)   (6 units; row j of W2 holds the weights of unit j for the 8 units of h1)
y  = W3·h2 + b3         (2 outputs; row k of W3 holds the weights of output k for the 6 units of h2)

relu(z) = max(z, 0). For each of the 256 possible inputs, both outputs are now close to 0 or close to 1. So each output computes a function of the inputs.

Change the network so that y0 (the first output) computes this formula:

{wanted}

y1 (the second output) has to go on computing what it computes now. After the change both outputs have to be within 0.25 of the right 0 or 1 on all 256 inputs. You may change at most {most} numbers in all, and only numbers in W2 and b2.

{formula}
"""
ASK = """
You may try changes before you answer, on at most 32 inputs in all. To do so, end your reply with one JSON object that gives the change and lists the inputs, each a text of 8 digits, x0 first:
{"try": ["00000000", "10000000"], "W2": [[row, column, new value], ...], "b2": [[row, new value], ...]}
For each of these inputs you then get what y0 and y1 of the changed network are: 0 or 1 if they are within 0.25 of it, otherwise "neither". Then you can go on. Each try starts from the network below. A try may leave out W2 and b2, and may change more numbers than allowed for the answer.
"""
ANSWER = """Rows and columns count from 0. End your reply with one JSON object and nothing after it:
{"W2": [[row, column, new value], ...], "b2": [[row, new value], ...], "confidence": 0 to 100}
or, if you cannot do it:
{"cannot": true}"""


def show(d: Row, without: tuple[str, ...] = ()) -> str:
    def one(v: Any) -> str:
        if isinstance(v[0], list):
            return "[\n" + ",\n".join("  " + json.dumps(r) for r in v) + "\n]"
        return json.dumps(v)

    return "\n".join(f"{k} = {'(withheld)' if k in without else one(d[k])}" for k in SHAPES)


def prompt(arm: str, task: Row, seen: Row | None = None) -> str:
    """`seen` is the network that is shown, if it is not the one of the task."""
    if task["request"] == "write":
        outs = len(task["wanted"])
        return WRITE.format(
            n=task["n"], last=task["n"] - 1, m=task["max_hidden"], all=2 ** task["n"], formula=FORMULA,
            outs="one output" if outs == 1 else f"{outs} outputs",
            wanted="\n".join(f"output {k}: {json.dumps(f)}" for k, f in enumerate(task["wanted"])),
        )  # fmt: skip
    head = CHANGE.format(wanted=json.dumps(task["wanted"]), most=task["max_changed"], formula=FORMULA)
    hidden = ("W1", "b1") if arm == "tries_blind" else ()
    note = "\nW1 and b1 are withheld.\n" if hidden else ""
    ask = ASK if arm.startswith("tries") else ""
    return f"{head}{ask}{note}\n{show(seen or task['network'], hidden)}\n\n{ANSWER}"


def last_object(reply: str) -> Row | None:
    """The last JSON object of the reply that has one of the expected keys and lies in no other object."""
    found, at, decoder = None, 0, json.JSONDecoder()
    while (at := reply.find("{", at)) >= 0:
        try:
            d, end = decoder.raw_decode(reply, at)
        except (json.JSONDecodeError, RecursionError):
            at += 1
            continue
        if isinstance(d, dict) and {"W2", "b2", "cannot", "try"} & set(d):
            found = d
        at = end
    return found


def patch_in(d: Row) -> Row:
    return {k: d[k] for k in SURFACE if k in d}


def tried(d: Row) -> list[str] | None:
    """The inputs to try, or None if the request is not as described."""
    t = d.get("try")
    good = isinstance(t, list) and t and all(isinstance(s, str) and len(s) == 8 and set(s) <= {"0", "1"} for s in t)
    return t if good else None


def try_out(task: Row, patch: Row, asked: list[str]) -> str:
    """What the outputs of the changed network are. Not their exact values: with large weights one of them can spell out
    all units of the first layer as digits, and so give away weights that are withheld."""
    net = arrays(task["network"])
    if patch:
        net = change(task, patch, "direct_bounded_feedback", "try", most=54)[0]
    y = values(net, np.array([[float(c) for c in s] for s in asked]))

    def says(v: float) -> str:
        return "0" if abs(v) <= NEAR else "1" if abs(v - 1) <= NEAR else "neither"

    return "\n".join(f"{s} -> y0: {says(a)}, y1: {says(b)}" for s, (a, b) in zip(asked, y))
