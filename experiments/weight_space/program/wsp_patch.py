"""Apply a weight program to a copy of a network, or refuse it. The base is never written.

Three records, all canonical JSON:

- **spec** (`neuralsurgeon.wsp-spec/v1`), from the owner of the task: the base by digest, tied tensors, the tensors
  that may change, the budget. The programmer cannot widen it.
- **program** (`neuralsurgeon.wsp-program/v1`), from the programmer: writes to numbered places, each with the digest
  of what must be there before.
- **record** (`neuralsurgeon.wsp-record/v1`), from this executor: everything by digest, and what really changed,
  counted from the bytes.

There are two operations, because WSP-0 needs no more: `set_slice` and `add_delta`. There is no way to name a file,
a module or a function."""

from __future__ import annotations

import argparse
import contextlib
import itertools
import math
import os
import re
import shutil
import struct
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wsp_tensors import CODES, NAME, Refused, Tensor, canonical, digest, dump, load, strict_json

EXECUTOR = "wsp-executor/1"
SPEC, PROGRAM, RECORD, DELTA = (f"neuralsurgeon.wsp-{k}/v1" for k in ("spec", "program", "record", "delta"))
ARMS = (
    "direct_no_feedback", "direct_bounded_feedback", "analytical_editor", "trained_compiler", "gradient_adapter",
    "merge", "activation_only", "retrieval", "prompt", "deterministic_code", "random_control",
)  # fmt: skip
MAX_OPS = 4096
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
HEX = re.compile(r"-?0x[01]\.[0-9a-f]{1,13}p[+-][0-9]{1,4}")
FILES = ("base-digest", "spec.json", "program.json", "delta.json", "record.json", "candidate.safetensors")


def keys(what: str, d: Any, wanted: set[str]) -> dict[str, Any]:
    if not isinstance(d, dict) or set(d) != wanted:
        raise Refused("keys", f"{what}: {sorted(set(d) ^ wanted) if isinstance(d, dict) else type(d).__name__}")
    return d


def record_of(what: str, data: bytes, schema: str, wanted: set[str]) -> dict[str, Any]:
    d = keys(what, strict_json(data), wanted | {"schema"})
    if d["schema"] != schema:
        raise Refused("schema", f"{what}: {d['schema']!r}")
    if canonical(d) != data:
        raise Refused("not-canonical", what)
    return d


def text(what: str, s: Any) -> str:
    if not isinstance(s, str) or not 0 < len(s) <= 200:
        raise Refused("value", what)
    return s


def number(s: Any, dtype: str) -> float:
    """A number as `float.hex()` writes it, which the type of the tensor holds exactly. Nothing is rounded silently."""
    if not isinstance(s, str) or not HEX.fullmatch(s):
        raise Refused("number", f"{s!r} is not a number in hexadecimal form")
    try:
        x = float.fromhex(s)
        same = struct.unpack("<" + CODES[dtype][0], struct.pack("<" + CODES[dtype][0], x))[0]
    except OverflowError:
        raise Refused("number", f"{s} is too large for {dtype}") from None
    if x.hex() != s or same != x:
        raise Refused("number", f"{s} has no exact {dtype} form, or another spelling")
    return x


@dataclass(frozen=True)
class Spec:
    base: str
    tied: tuple[frozenset[str], ...]
    surface: frozenset[str]
    max_changed: int
    max_norm: float | None

    @classmethod
    def read(cls, data: bytes) -> Spec:
        d = record_of("spec", data, SPEC, {"name", "base", "surface", "budget"})
        text("spec.name", d["name"])
        base = keys("spec.base", d["base"], {"weights_digest", "tied"})
        budget = keys("spec.budget", d["budget"], {"max_changed", "max_norm"})
        if not isinstance(base["weights_digest"], str) or not DIGEST.fullmatch(base["weights_digest"]):
            raise Refused("value", "spec.base.weights_digest")
        for group in [d["surface"], base["tied"], *(base["tied"] if isinstance(base["tied"], list) else [])]:
            if not isinstance(group, list):
                raise Refused("value", "surface and tied are lists")
        for group in [d["surface"], *base["tied"]]:
            if not all(isinstance(n, str) and NAME.fullmatch(n) for n in group) or group != sorted(set(group)):
                raise Refused("value", "lists of tensors are sorted, without repetition")
        if type(budget["max_changed"]) is not int or budget["max_changed"] < 0:
            raise Refused("value", "spec.budget.max_changed")
        norm = None if budget["max_norm"] is None else number(budget["max_norm"], "F64")
        tied = tuple(frozenset(g) for g in base["tied"])
        return cls(base["weights_digest"], tied, frozenset(d["surface"]), budget["max_changed"], norm)


@dataclass(frozen=True)
class Candidate:
    weights: bytes
    delta: bytes
    record: bytes

    @property
    def digest(self) -> str:
        return digest(self.weights)


def places(op: dict[str, Any], t: Tensor) -> list[int]:
    index = op["index"]
    if not isinstance(index, list) or not index or any(type(i) is not int for i in index):
        raise Refused("index", "a list of whole numbers that is not empty")
    if any(a >= b for a, b in itertools.pairwise(index)):
        raise Refused("index", "the places are not in rising order, or one occurs twice")
    if index[0] < 0 or index[-1] >= t.size:
        raise Refused("index", f"{index[0]} to {index[-1]} in a tensor of {t.size}")
    return index


def apply(base: bytes, spec_bytes: bytes, program_bytes: bytes) -> Candidate:
    """Everything is checked before anything is made. Raises `Refused`; there is no partial result."""
    spec = Spec.read(spec_bytes)
    if digest(base) != spec.base:
        raise Refused("parent", f"the spec is for {spec.base}, the base is {digest(base)}")
    tensors = load(base)
    if missing := (spec.surface | frozenset().union(*spec.tied)) - set(tensors):
        raise Refused("tensor", f"the spec names {sorted(missing)}, the base has none")
    program = record_of("program", program_bytes, PROGRAM, {"spec_digest", "arm", "producer", "ops"})
    if program["spec_digest"] != digest(spec_bytes):
        raise Refused("parent", "the program was written for another spec")
    if program["arm"] not in ARMS:
        raise Refused("value", f"arm {program['arm']!r}")
    text("program.producer", program["producer"])
    if not isinstance(program["ops"], list) or len(program["ops"]) > MAX_OPS:
        raise Refused("too-large", f"a list of at most {MAX_OPS} operations")

    after: dict[str, bytearray] = {}
    written: dict[str, set[int]] = {}
    for op in program["ops"]:
        kind = op.get("op") if isinstance(op, dict) else None
        if kind not in ("set_slice", "add_delta"):
            raise Refused("operation", repr(kind))
        keys(kind, op, {"op", "tensor", "index", "before", "values"})
        name = op["tensor"]
        if not isinstance(name, str) or name not in spec.surface:
            raise Refused("surface", f"{name!r} may not change")
        if any(name in group for group in spec.tied):
            raise Refused("tied", f"{name} shares its numbers with another tensor")
        t = tensors[name]
        index = places(op, t)
        if not isinstance(op["values"], list) or len(op["values"]) != len(index):
            raise Refused("shape", f"{name}: {len(index)} places and another number of values")
        if again := written.setdefault(name, set()) & set(index):
            raise Refused("overlap", f"{name}: place {min(again)} is written twice")
        written[name] |= set(index)
        code, size = CODES[t.dtype]
        before = b"".join(t.data[i * size : (i + 1) * size] for i in index)
        if op["before"] != digest(before):
            raise Refused("before", f"{name}: other numbers are there than the program expects")
        out = after.setdefault(name, bytearray(t.data))
        for i, old, s in zip(index, struct.unpack(f"<{len(index)}{code}", before), op["values"]):
            new = number(s, t.dtype)
            if kind == "add_delta":
                new += old
            try:
                struct.pack_into("<" + code, out, i * size, new)  # rounds a sum to the nearest number, ties to even
            except OverflowError:
                raise Refused("not-finite", f"{name}: place {i}") from None
            if not math.isfinite(struct.unpack_from("<" + code, out, i * size)[0]):
                raise Refused("not-finite", f"{name}: place {i}")

    changed, squares = [], []
    for name in sorted(after):
        t, new_t = tensors[name], Tensor(tensors[name].dtype, tensors[name].shape, bytes(after[name]))
        size = CODES[t.dtype][1]
        old_n, new_n = t.numbers(), new_t.numbers()
        index = [i for i in range(t.size) if t.data[i * size : (i + 1) * size] != new_t.data[i * size : (i + 1) * size]]
        if index:
            pick = [slice(i * size, (i + 1) * size) for i in index]
            changed.append({
                "tensor": name, "index": index,
                "before": b"".join(t.data[p] for p in pick).hex(), "after": b"".join(new_t.data[p] for p in pick).hex(),
            })  # fmt: skip
            squares += [(new_n[i] - old_n[i]) ** 2 for i in index]
        tensors[name] = new_t
    total, norm = len(squares), math.sqrt(math.fsum(squares))
    if total > spec.max_changed:
        raise Refused("budget", f"{total} numbers change, at most {spec.max_changed}")
    if not math.isfinite(norm) or (spec.max_norm is not None and norm > spec.max_norm):
        raise Refused("budget", f"the change has norm {norm}, at most {spec.max_norm}")
    weights = dump(tensors)
    delta = canonical({"schema": DELTA, "base": spec.base, "candidate": digest(weights), "changed": changed})
    record = {
        "schema": RECORD, "executor": EXECUTOR, "base": spec.base, "spec": digest(spec_bytes),
        "program": digest(program_bytes), "delta": digest(delta), "candidate": digest(weights),
        "changed": {c["tensor"]: len(c["index"]) for c in changed},
        "total_changed": total, "norm": norm.hex(),
    }  # fmt: skip
    return Candidate(weights, delta, canonical(record))


def take_back(candidate: bytes, delta_bytes: bytes) -> bytes:
    """The base, bit for bit, from the stored bits. No subtraction, which would round."""
    d = record_of("delta", delta_bytes, DELTA, {"base", "candidate", "changed"})
    if digest(candidate) != d["candidate"]:
        raise Refused("parent", "the delta belongs to another candidate")
    tensors = load(candidate)
    for c in d["changed"]:
        t = tensors[c["tensor"]]
        size, data, old = CODES[t.dtype][1], bytearray(t.data), bytes.fromhex(c["before"])
        for k, i in enumerate(c["index"]):
            data[i * size : (i + 1) * size] = old[k * size : (k + 1) * size]
        tensors[c["tensor"]] = Tensor(t.dtype, t.shape, bytes(data))
    base = dump(tensors)
    if digest(base) != d["base"]:
        raise Refused("parent", "taking the delta back does not give the base")
    return base


def write_op(tensor: str, t: Tensor, new: dict[int, float]) -> dict[str, Any]:
    """The `set_slice` that puts these numbers at these places."""
    size = CODES[t.dtype][1]
    index = sorted(new)
    before = digest(b"".join(t.data[i * size : (i + 1) * size] for i in index))
    return {
        "op": "set_slice",
        "tensor": tensor,
        "index": index,
        "before": before,
        "values": [new[i].hex() for i in index],
    }


def publish(
    folder: Path, base: Path, spec: bytes, program: bytes, step: Callable[[str], None] = lambda _: None
) -> Path:
    """Apply, write everything beside each other, read it back, and only then give it its name, in one move.

    The name is the digest of the candidate and the program. A crash before the move leaves nothing under a final name.
    `step` is for tests."""
    data = base.read_bytes()
    made = apply(data, spec, program)
    contents = dict(zip(FILES, (digest(data).encode(), spec, program, made.delta, made.record, made.weights)))
    final = folder / (made.digest[7:23] + "-" + digest(program)[7:15])
    folder.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=".staged-", dir=folder))
    try:
        for name, content in contents.items():
            step(f"before {name}")
            with (staged / name).open("xb") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
        step("before check")
        if any((staged / n).read_bytes() != c for n, c in contents.items()):
            raise OSError("the staged files are not what was written")
        step("before move")
        if final.exists():
            if any((final / n).read_bytes() != c for n, c in contents.items()):
                raise FileExistsError(f"{final} exists with other content")
            return final
        os.rename(staged, final)
        with contextlib.suppress(OSError):
            fd = os.open(folder, os.O_RDONLY)
            os.fsync(fd)
            os.close(fd)
        step("after move")
        return final
    finally:
        shutil.rmtree(staged, ignore_errors=True)


def replay(folder: Path, base: Path) -> str:
    """Do it again from the stored files and compare every byte. Returns the digest of the candidate."""
    stored = {n: (folder / n).read_bytes() for n in FILES}
    made = apply(base.read_bytes(), stored["spec.json"], stored["program.json"])
    again = {"delta.json": made.delta, "record.json": made.record, "candidate.safetensors": made.weights}
    if wrong := [n for n, c in again.items() if stored[n] != c]:
        raise Refused("replay", f"{wrong} differ")
    if take_back(made.weights, made.delta) != base.read_bytes():
        raise Refused("replay", "the base does not come back")
    return made.digest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Replay stored patches: pairs of a folder and its base.")
    p.add_argument("pairs", nargs="+", type=Path)
    a = p.parse_args()
    for where, parent in zip(a.pairs[::2], a.pairs[1::2]):
        print(where, replay(where, parent))
