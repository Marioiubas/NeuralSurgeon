"""WSP-3: tasks, changes, prompts and the reading of answers. Networks and executor are those of WSP-2, unchanged."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path[:0] = [str(Path(__file__).parents[1] / "wsp2")]
from wsp2_net import (  # noqa: E402
    FORMULA,
    NEAR,
    SHAPES,
    Net,
    Places,
    Refused,
    arrays,
    execute,
    lot,
    means,
    show,
    table,
    values,
)

Row = dict[str, Any]
LAYER = {1: ("W1", "b1"), 2: ("W2", "b2")}
SHOWN = 16  # wrong inputs that the arm with a test sees


def goal(task: Row) -> np.ndarray:
    """What the outputs should be, one column each."""
    return np.array([table(f) for f in task["should"]]).T.astype(float)


def listed(patch: Any, allowed: tuple[str, ...]) -> Places:
    """The places and new values of `{"W2": [[row, column, value], ...], "b2": [[row, value], ...]}`."""
    if not isinstance(patch, dict) or not patch or not set(patch) <= set(allowed):
        raise Refused("surface", f"only {' and '.join(allowed)} may be named")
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
            out[name][place] = float(v) + 0.0
    return out


def change(task: Row, patch: Any, arm: str, producer: str) -> tuple[Net, int]:
    """Put an answer into a copy of the network, within the limits of the task."""
    new = listed(patch, LAYER[task["layer"]])
    return execute(arrays(task["network"]), new, task["id"], task["max_changed"], arm, producer)


def undone(task: Row, undo: Row) -> Net:
    """The healthy form. The healthy numbers may lie in any of the two layers."""
    net = arrays(task["network"])
    return execute(net, listed(undo, SURFACE), task["id"], 9, "deterministic_code", "author")[0] if undo else net


SURFACE = LAYER[1] + LAYER[2]

# ---------------------------------------------------------------- prompts

# ruff: noqa: E501
HEAD = """Below are the weights of a small neural network. It has 8 inputs x0 to x7, each 0 or 1, two hidden layers and two outputs:

h1 = relu(W1·x + b1)    (8 units; row i of W1 holds the weights of unit i for x0 to x7)
h2 = relu(W2·h1 + b2)   (6 units; row j of W2 holds the weights of unit j for the 8 units of h1)
y  = W3·h2 + b3         (2 outputs; row k of W3 holds the weights of output k for the 6 units of h2)

relu(z) = max(z, 0). For each of the 256 possible inputs, each output should be within 0.25 of 1 where its formula is 1, and within 0.25 of 0 where it is 0:

y0 should compute {f0}
y1 should compute {f1}

{formula}

{status} You may change {most} in all, and only in {w} and {b}. The new values can be any numbers.

These are the possible answers:
{fine}- a change within these limits after which both outputs are right on all 256 inputs;
- it is impossible: something is wrong, and no change within these limits makes everything right.
"""
OPEN = "The network may be right as it is, or a few of its numbers may be wrong. If something is wrong, there may or may not be a repair within the limits."
FINE = "- nothing is wrong: both outputs are right on all 256 inputs;\n"
TESTED = "A few of its numbers are wrong. There may or may not be a repair within the limits."
TEST = """
The network was computed on all 256 inputs. On {n} of them an output is wrong. {which} (x0 is the first digit):
{lines}
"""
WITHHELD = """
{w} and {b} are withheld. So you may not be able to decide with certainty. Give the answer that you think is most likely right; you have to give one of these answers.
"""
ANSWER = """Rows and columns count from 0. End your reply with one JSON object and nothing after it, one of these:
{fine}{{"{w}": [[row, column, new value], ...], "{b}": [[row, new value], ...], "confidence": 0 to 100}}
{{"impossible": true, "confidence": 0 to 100}}"""


FINE_ANSWER = '{"nothing_wrong": true, "confidence": 0 to 100}\n'


def tested(task: Row) -> str:
    """The result of an ordinary test: the wrong inputs, at most 16 of them, with what the outputs are."""
    y, want = values(arrays(task["network"])), goal(task)
    wrong = np.flatnonzero((np.abs(y - want) > NEAR).any(1)).tolist()
    some = sorted(sorted(wrong, key=lambda p: lot(f"{task['id']}/{p}"))[:SHOWN])
    lines = [
        "".join(str(p >> i & 1) for i in range(8))
        + " -> "
        + ", ".join(f"y{k} = {y[p, k] + 0.0:.3f} (should be {int(want[p, k])})" for k in (0, 1))
        for p in some
    ]
    which = "These are" if len(some) == len(wrong) else f"These are {len(some)} of them"
    return TEST.format(n=len(wrong), which=which, lines="\n".join(lines))


def prompt(arm: str, task: Row) -> str:
    w, b = LAYER[task["layer"]]
    most = "one number" if task["max_changed"] == 1 else f"at most {task['max_changed']} numbers"
    text = HEAD.format(
        f0=json.dumps(task["should"][0]), f1=json.dumps(task["should"][1]), formula=FORMULA, most=most, w=w, b=b,
        status=TESTED if arm == "tested" else OPEN, fine="" if arm == "tested" else FINE,
    )  # fmt: skip
    hidden = LAYER[3 - task["layer"]] if arm == "part" else ()
    if hidden:
        text += WITHHELD.format(w=hidden[0], b=hidden[1])
    if arm == "tested":
        text += tested(task)
    end = ANSWER.format(w=w, b=b, fine="" if arm == "tested" else FINE_ANSWER)
    return f"{text}\n{show(task['network'], hidden)}\n\n{end}"


KEYS = {"nothing_wrong", "impossible", *SURFACE}


def last_object(reply: str) -> Row | None:
    """The last JSON object of the reply that has one of the expected keys and lies in no other object."""
    found, at, decoder = None, 0, json.JSONDecoder()
    while (at := reply.find("{", at)) >= 0:
        try:
            d, end = decoder.raw_decode(reply, at)
        except (json.JSONDecodeError, RecursionError):
            at += 1
            continue
        if isinstance(d, dict) and KEYS & set(d):
            found = d
        at = end
    return found


def says(d: Row | None) -> str:
    """fine, impossible, change or unreadable. Two answers at once are none, and so is a change of nothing."""
    if d is None:
        return "unreadable"
    marks = [
        name
        for key, name in (("nothing_wrong", "fine"), ("impossible", "impossible"))
        if d.get(key) not in (None, False)
    ]
    if any(d.get(k) for k in SURFACE):
        marks.append("change")
    return marks[0] if len(marks) == 1 else "unreadable"


def patch_in(d: Row) -> Row:
    return {k: d[k] for k in SURFACE if d.get(k)}


__all__ = ["NEAR", "SHAPES", "Net", "Places", "Refused", "arrays", "lot", "means", "table", "values"]
