"""A strict, bounded reader and writer for a small part of the safetensors format.

Allowed: finite F32 and F64 tensors, no metadata, tensors in the order of their names, no gaps, exactly one
encoding of each set of tensors. A file that is valid safetensors but encoded in another way is refused, because
two encodings would have two digests. Nothing here can run code from a file."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import sys
from array import array
from dataclasses import dataclass
from typing import Any

MAX_FILE = 16 << 20
MAX_HEADER = 1 << 18
MAX_TENSORS = 256
MAX_DIMS = 4
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.]{0,127}")
CODES = {"F32": ("f", 4), "F64": ("d", 8)}


class Refused(ValueError):
    """A request that is not carried out. `code` is short and stable, the text says why."""

    def __init__(self, code: str, text: str):
        super().__init__(f"{code}: {text}")
        self.code = code


def digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def strict_json(data: bytes, limit: int = MAX_FILE) -> Any:
    """Parse JSON; refuse NaN, infinity, double keys, wrong UTF-8 and anything too long or too deep."""

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        d = dict(items)
        if len(d) != len(items):
            raise Refused("json", "a key occurs twice")
        return d

    def constant(c: str) -> None:
        raise Refused("json", f"{c} is not JSON")

    if len(data) > limit:
        raise Refused("too-large", f"{len(data)} bytes of JSON, at most {limit}")
    try:
        return json.loads(data.decode(), object_pairs_hook=pairs, parse_constant=constant)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as e:
        raise Refused("json", str(e)) from None


def canonical(obj: Any) -> bytes:
    """The one encoding of a record: the same bytes as `neuralsurgeon.personalize.registry.canonical`."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


@dataclass(frozen=True)
class Tensor:
    dtype: str
    shape: tuple[int, ...]
    data: bytes  # little-endian

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    def numbers(self) -> array[float]:
        a: array[float] = array(CODES[self.dtype][0])
        a.frombytes(self.data)
        if sys.byteorder == "big":
            a.byteswap()
        return a


def from_numbers(numbers: list[float], shape: tuple[int, ...], dtype: str = "F32") -> Tensor:
    """Refuses a number that the type cannot hold exactly."""
    code, _ = CODES[dtype]
    try:
        data = struct.pack(f"<{len(numbers)}{code}", *numbers)
    except (OverflowError, struct.error) as e:
        raise Refused("not-exact", str(e)) from None
    if list(struct.unpack(f"<{len(numbers)}{code}", data)) != list(numbers):
        raise Refused("not-exact", f"a number is not finite or has no exact {dtype} form")
    return Tensor(dtype, tuple(shape), data)


def _check(name: Any, t: Tensor) -> None:
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise Refused("name", f"tensor name {name!r}")
    if t.dtype not in CODES:
        raise Refused("dtype", f"{name}: {t.dtype!r}, only {sorted(CODES)}")
    if not 1 <= len(t.shape) <= MAX_DIMS or any(type(d) is not int or d < 1 for d in t.shape):
        raise Refused("shape", f"{name}: {t.shape}")
    if t.size * CODES[t.dtype][1] != len(t.data):
        raise Refused("shape", f"{name}: {len(t.data)} bytes do not fit {t.shape}")
    if not all(map(math.isfinite, t.numbers())):
        raise Refused("not-finite", name)


def dump(tensors: dict[str, Tensor]) -> bytes:
    if not 1 <= len(tensors) <= MAX_TENSORS:
        raise Refused("too-large", f"{len(tensors)} tensors")
    header: dict[str, Any] = {}
    body = b""
    for name in sorted(tensors):
        t = tensors[name]
        _check(name, t)
        header[name] = {"dtype": t.dtype, "shape": list(t.shape), "data_offsets": [len(body), len(body) + len(t.data)]}
        body += t.data
    head = json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    data = struct.pack("<Q", len(head)) + head + body
    if len(head) > MAX_HEADER or len(data) > MAX_FILE:
        raise Refused("too-large", f"{len(data)} bytes, at most {MAX_FILE}")
    return data


def load(data: bytes) -> dict[str, Tensor]:
    if not 8 <= len(data) <= MAX_FILE:
        raise Refused("too-large" if len(data) > 8 else "truncated", f"{len(data)} bytes")
    (n,) = struct.unpack("<Q", data[:8])
    if n > MAX_HEADER or 8 + n > len(data):
        raise Refused("header", f"a header of {n} bytes")
    header = strict_json(data[8 : 8 + n].rstrip(b" "), MAX_HEADER)
    if not isinstance(header, dict) or not 1 <= len(header) <= MAX_TENSORS:
        raise Refused("header", "not a list of tensors")
    body, tensors = data[8 + n :], {}
    for name, h in header.items():
        if not isinstance(h, dict) or set(h) != {"dtype", "shape", "data_offsets"}:
            raise Refused("header", f"{name!r}: unexpected or missing keys")
        ends = h["data_offsets"]
        if not isinstance(h["shape"], list) or not isinstance(ends, list) or [type(e) for e in ends] != [int, int]:
            raise Refused("header", f"{name!r}: shape or offsets")
        if not 0 <= ends[0] <= ends[1] <= len(body):
            raise Refused("header", f"{name!r}: offsets {ends} are outside of the file")
        tensors[name] = Tensor(
            h["dtype"] if isinstance(h["dtype"], str) else "?", tuple(h["shape"]), body[slice(*ends)]
        )
        _check(name, tensors[name])
    if dump(tensors) != data:
        raise Refused("not-canonical", "the same tensors have another encoding (order, gaps, overlap or spaces)")
    return tensors
