"""Processes and the network of a run. Needs nothing but the standard library."""

from __future__ import annotations

import fcntl
import socket
import struct
from pathlib import Path


def loopback_up() -> None:
    names = {n for _, n in socket.if_nameindex()}
    if names != {"lo"}:
        raise SystemExit(f"run this in a network namespace of its own; interfaces here: {sorted(names)}")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        fcntl.ioctl(s, 0x8914, struct.pack("16sh", b"lo", 0x1 | 0x40))  # SIOCSIFFLAGS: up, running


def children(pid: int) -> list[int]:
    """All processes that `pid` started, directly or not."""
    parent = {}
    for p in Path("/proc").iterdir():
        try:
            if p.name.isdigit():
                parent[int(p.name)] = int((p / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except OSError:
            continue
    out, new = [], [pid]
    while new:
        new = [c for c, q in parent.items() if q in new]
        out += new
    return out
