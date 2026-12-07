"""Recording data-parallel training (DDP and similar): one run per rank, and
surgery that every rank applies at the same step.

Call ``inspect()`` on every rank. Runs then go to ``<runs>/<name>/rank-<k>/``.
The ranks agree on ``<name>`` through the process group's key-value store
(no collective, so a rank that never calls ``inspect()`` can't hang the others).

Surgery: commands go to rank 0 (``neuralsurgeon surgery runs/<name>``). Rank 0
publishes each one to the store for a step two boundaries ahead, and every
rank applies it at that step. Under DDP ranks are less than one optimizer step
apart (each step's backward all-reduces), so all ranks see the command in
time. Applying a change on one rank only would silently desync the replicas.
"""

from __future__ import annotations

import itertools
import json
import os
import warnings
from datetime import timedelta
from pathlib import Path

_SESSIONS = itertools.count()
LEAD_STEPS = 2  # commands apply this many step boundaries after rank 0 reads them
_JOIN_TIMEOUT = float(os.environ.get("NEURALSURGEON_DIST_TIMEOUT", "30"))


def _store():
    try:
        from torch.distributed import distributed_c10d as c10d

        return c10d._get_default_store()
    except Exception:  # private API: degrade to uncoordinated per-rank runs
        return None


def world() -> tuple[int, int]:
    """(rank, world_size) of the default process group, or (0, 1)."""
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
    except Exception:
        pass
    return 0, 1


class DistContext:
    """Per-session coordination state shared by the recorder and the surgeon."""

    def __init__(self, rank: int, world_size: int, store, prefix: str):
        self.rank = rank
        self.world_size = world_size
        self.store = store
        self.prefix = prefix
        self._next_seq = 0  # next command to read
        self._pub_seq = 0  # next command to publish (rank 0)
        self.pending: list[dict] = []
        self.problem: str | None = None  # why this rank records without coordination

    # ------------------------------------------------------------ joining
    def join(self) -> None:
        if self.store is not None:
            self.store.add(f"{self.prefix}/joined", 1)

    def joined(self) -> int:
        return int(self.store.add(f"{self.prefix}/joined", 0)) if self.store is not None else 1

    # ----------------------------------------------------------- commands
    def publish(self, cmd: dict, apply_at: int) -> None:
        key = f"{self.prefix}/cmd/{self._pub_seq}"
        self._pub_seq += 1
        self.store.set(key, json.dumps({"cmd": cmd, "apply_at": apply_at}))
        # the count goes up only after the command is stored, so readers never see
        # a count whose last key is missing (Store.check isn't on every torch version)
        self.store.add(f"{self.prefix}/ncmds", 1)

    def fetch(self) -> None:
        """Read every command published since the last call (non-blocking)."""
        if self.store is None:
            return
        published = int(self.store.add(f"{self.prefix}/ncmds", 0))
        while self._next_seq < published:
            entry = json.loads(self.store.get(f"{self.prefix}/cmd/{self._next_seq}"))
            entry["seq"] = self._next_seq
            self.pending.append(entry)
            self._next_seq += 1

    def due(self, step: int) -> list[dict]:
        out = [e for e in self.pending if e["apply_at"] <= step]
        self.pending = [e for e in self.pending if e["apply_at"] > step]
        for e in out:
            if e["apply_at"] < step:
                e["late"] = step - e["apply_at"]
        return out


def setup(runs_dir: Path, name: str, slug: str) -> tuple[Path | None, str, DistContext | None]:
    """Agree on the group directory; return (this rank's run path, name, context)."""
    rank, ws = world()
    if ws <= 1:
        return None, name, None
    n = next(_SESSIONS)
    store = _store()
    prefix = f"neuralsurgeon/s{n}"
    group = None
    problem = None
    if store is not None:
        if rank == 0:
            group = runs_dir / slug
            i = 1
            while group.exists():
                i += 1
                group = runs_dir / f"{slug}-{i}"
            group.mkdir(parents=True, exist_ok=True)
            store.set(f"{prefix}/group", json.dumps({"path": str(group.resolve()), "name": name}))
        else:
            try:
                store.wait([f"{prefix}/group"], timedelta(seconds=_JOIN_TIMEOUT))
                info = json.loads(store.get(f"{prefix}/group"))
                group, name = Path(info["path"]), info["name"]
            except Exception as e:
                # Rank 0 isn't recording, or this process opened a different number of
                # sessions than rank 0 did (the key prefix counts them). Record alone.
                store = None
                problem = (
                    f"rank {rank}: rank 0 did not publish session {n} ({prefix}/group) within "
                    f"{_JOIN_TIMEOUT:g}s ({type(e).__name__}). Either rank 0 is not recording, or the ranks "
                    "opened different numbers of sessions; this rank records alone, without "
                    "group directory or synchronized surgery."
                )
                warnings.warn(problem, stacklevel=3)
    if group is None:
        group = runs_dir / slug
    ctx = DistContext(rank, ws, store, prefix)
    ctx.problem = problem
    return group / f"rank-{rank}", name, ctx


def group_of(run_path: Path) -> tuple[Path, list[Path]] | None:
    """For a rank run directory, its group directory and all rank runs in it."""
    p = Path(run_path)
    if not p.name.startswith("rank-"):
        return None
    ranks = sorted(
        (q for q in p.parent.glob("rank-*") if (q / "meta.json").exists()),
        key=lambda q: int(q.name.split("-", 1)[1]) if q.name.split("-", 1)[1].isdigit() else 1 << 30,
    )
    return p.parent, ranks


def control_target(run: str | os.PathLike) -> Path:
    """Where to send surgery for `run`: rank 0 of a distributed group."""
    p = Path(run)
    if not (p / "meta.json").exists() and (p / "rank-0" / "meta.json").exists():
        return p / "rank-0"
    return p


__all__ = ["DistContext", "setup", "world", "group_of", "control_target", "LEAD_STEPS"]
