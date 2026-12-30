"""Run store: an append-only directory of Parquet and JSON files.

Layout of a run directory::

    meta.json         run name, creation time, config, model summary
    tensors.json      [{id, name, kind, module, module_type, order, shape}]
    stats/*.parquet   long format: step, tensor, <one column per stat>
    hist/*.parquet    step, tensor, counts (list<float32>), sampled steps only
    scalars/*.parquet step, key, value (loss, lr, user-logged values)
    events.jsonl      discrete events (mode problems, uncleared grads, ...)
    findings.json     output of the diagnosis engine

The format is documented in docs/FORMAT.md so other tools can read or write it.
"""

from __future__ import annotations

import collections
import contextlib
import json
import os
import queue
import sys
import threading
import time
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ._stats import HIST_BINS, STAT_NAMES, hist_edges

FORMAT_VERSION = 1
MAX_WAITING_EVENTS = 10_000


def _stats_schema() -> pa.Schema:
    fields = [pa.field("step", pa.int32()), pa.field("tensor", pa.int32())]
    fields += [pa.field(n, pa.float32()) for n in STAT_NAMES]
    return pa.schema(fields)


class RunWriter:
    """Buffers rows and writes Parquet parts from a background thread."""

    def __init__(
        self,
        path: str | os.PathLike,
        flush_every: int = 200,
        flush_secs: float = 5.0,
        on_flush=None,
        max_pending_bytes: int = 256 * 2**20,
    ):
        self.path = Path(path)
        # Never block training on a slow disk, and never grow without bound:
        # past max_pending_bytes of unwritten data, batches are dropped and counted.
        self.max_pending_bytes = max_pending_bytes
        self.pending_bytes = 0
        # Batches that could not be written (disk full) are counted here too, and events.
        self.dropped = {"batches": 0, "steps": 0, "bytes": 0, "events": 0}
        self.flush_secs = flush_secs
        self.on_flush = on_flush
        self._last_flush = time.time()
        for sub in ("stats", "hist", "scalars"):
            (self.path / sub).mkdir(parents=True, exist_ok=True)
        self.flush_every = flush_every
        self._stats_steps: list[np.ndarray] = []
        self._stats_tensors: list[np.ndarray] = []
        self._stats_values: list[np.ndarray] = []
        self._hist: list[tuple[int, int, np.ndarray]] = []
        self._scalars: list[tuple[int, str, float]] = []
        self._pending_steps = 0
        self._part = 0
        self._q: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._worker, name="neuralsurgeon-writer", daemon=True)
        self._events = open(self.path / "events.jsonl", "ab", buffering=0)  # noqa: SIM115 (closed in close())
        self._events_waiting: collections.deque[bytes] = collections.deque()  # not on the disk yet
        self._events_lock = threading.Lock()
        self._lock = threading.Lock()
        self._thread.start()

    # -- writing -----------------------------------------------------------
    def write_json(self, name: str, obj: Any) -> None:
        text = strict_json(obj, indent=1)
        atomic_write(self.path / name, lambda tmp: tmp.write_text(text))

    def add_stats(self, step: int, tensor_ids: np.ndarray, values: np.ndarray) -> None:
        with self._lock:
            self._stats_steps.append(np.full(len(tensor_ids), step, dtype=np.int32))
            self._stats_tensors.append(tensor_ids.astype(np.int32))
            self._stats_values.append(values.astype(np.float32))

    def add_hist(self, step: int, tensor_id: int, counts: np.ndarray) -> None:
        with self._lock:
            self._hist.append((step, tensor_id, counts.astype(np.float32)))

    def add_scalar(self, step: int, key: str, value: float) -> None:
        with self._lock:
            self._scalars.append((step, key, float(value)))

    def add_event(self, step: int, type_: str, **data: Any) -> None:
        """Append to events.jsonl. If the disk is full the event waits for the next try, and
        is counted as dropped if it still can't be written when the run closes."""
        rec = {"step": step, "type": type_, "time": time.time(), **data}
        with self._events_lock:
            self._events_waiting.append((strict_json(rec) + "\n").encode())
            if len(self._events_waiting) > MAX_WAITING_EVENTS:
                self._events_waiting.popleft()
                self.dropped["events"] += 1
            self._write_events()

    def _write_events(self) -> None:
        while self._events_waiting:
            line = self._events_waiting[0]
            end = None
            try:
                end = os.fstat(self._events.fileno()).st_size
                if self._events.write(line) != len(line):
                    raise OSError("only part of the line was written")
            except OSError as e:
                if end is not None:  # never leave half a line in the middle of the file
                    with contextlib.suppress(OSError):
                        os.ftruncate(self._events.fileno(), end)
                if len(self._events_waiting) == 1:
                    print(f"[neuralsurgeon] failed to write an event: {e!r}")
                return
            self._events_waiting.popleft()

    def end_step(self) -> None:
        self._pending_steps += 1
        if self._pending_steps >= self.flush_every or (
            self.flush_secs and time.time() - self._last_flush >= self.flush_secs
        ):
            self.flush()
            if self.on_flush is not None:
                self.on_flush()

    def flush(self) -> None:
        self._last_flush = time.time()
        with self._lock:
            batch = (
                self._stats_steps,
                self._stats_tensors,
                self._stats_values,
                self._hist,
                self._scalars,
                self._part,
            )
            self._stats_steps, self._stats_tensors, self._stats_values = [], [], []
            self._hist, self._scalars = [], []
            self._part += 1
            nsteps = self._pending_steps
            self._pending_steps = 0
        size = (
            sum(a.nbytes for a in batch[0])
            + sum(a.nbytes for a in batch[1])
            + sum(a.nbytes for a in batch[2])
            + sum(h[2].nbytes + 8 for h in batch[3])
            + 32 * len(batch[4])
        )
        with self._lock:
            pending = self.pending_bytes
        if pending + size > self.max_pending_bytes and size > 0:
            self._lost(batch, nsteps, size, "the queue of unwritten data is full")
            return
        with self._lock:  # the writer thread decrements it
            self.pending_bytes += size
        self._q.put((batch, nsteps, size))

    def _lost(self, batch, nsteps: int, size: int, reason: str) -> None:
        """Count a batch that is not in the run, and put an event on the timeline."""
        steps = [int(a[0]) for a in batch[0] if len(a)] + [int(s[0]) for s in batch[4]]
        with self._lock:
            self.dropped["batches"] += 1
            self.dropped["steps"] += nsteps
            self.dropped["bytes"] += size
            dropped = dict(self.dropped)
        first, last = (min(steps), max(steps)) if steps else (-1, -1)
        self.add_event(last, "dropped_records", first_step=first, reason=reason, **dropped)

    def drain(self, timeout: float = 30.0) -> bool:
        """Wait until the writer thread has written every queued batch."""
        end = time.time() + timeout
        while time.time() < end:
            with self._lock:
                busy = self.pending_bytes > 0
            if not busy and self._q.empty():
                return True
            time.sleep(0.01)
        return False

    @property
    def closed(self) -> bool:
        return self._events.closed

    def close(self) -> None:
        """Write everything still queued. `dropped` is final after this."""
        self.flush()
        self._q.put(None)
        self._thread.join()
        with self._events_lock:
            self._write_events()
            self.dropped["events"] += len(self._events_waiting)
            self._events_waiting.clear()
            self._events.close()

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            batch, nsteps, size = item
            try:
                self._write_batch(*batch)
            except Exception as e:  # never take the training loop down
                print(f"[neuralsurgeon] failed to write data: {e!r}")
                self._lost(batch, nsteps, size, repr(e))
            finally:
                with self._lock:
                    self.pending_bytes -= size

    @staticmethod
    def _write(table, path: Path) -> None:
        # write then rename, so a reader of a live run never sees a partial file
        atomic_write(path, lambda tmp: pq.write_table(table, tmp))

    def _write_batch(self, steps, tensors, values, hist, scalars, part) -> None:
        name = f"part-{part:05d}.parquet"
        if steps:
            v = np.concatenate(values)
            cols = {"step": np.concatenate(steps), "tensor": np.concatenate(tensors)}
            for i, n in enumerate(STAT_NAMES):
                cols[n] = v[:, i]
            self._write(pa.table(cols, schema=_stats_schema()), self.path / "stats" / name)
        if hist:
            t = pa.table(
                {
                    "step": pa.array([h[0] for h in hist], pa.int32()),
                    "tensor": pa.array([h[1] for h in hist], pa.int32()),
                    "counts": pa.array([h[2].tolist() for h in hist], pa.list_(pa.float32(), HIST_BINS)),
                }
            )
            self._write(t, self.path / "hist" / name)
        if scalars:
            t = pa.table(
                {
                    "step": pa.array([s[0] for s in scalars], pa.int32()),
                    "key": pa.array([s[1] for s in scalars], pa.string()),
                    "value": pa.array([s[2] for s in scalars], pa.float64()),
                }
            )
            self._write(t, self.path / "scalars" / name)


def claim_dir(parent: Path, name: str, inside: str | None = None) -> Path:
    """Create ``parent/name``, or ``name-2``, ``name-3``, ... if that is taken, and return it.

    Creating the directory is what claims the name, so two processes that start at the
    same moment never get the same one. With `inside`, the directory claimed is that one
    in it: ``name`` may exist, ``name/inside`` may not."""
    i = 1
    while True:
        d = Path(parent) / (name if i == 1 else f"{name}-{i}")
        if inside is not None:
            d = d / inside
        d.parent.mkdir(parents=True, exist_ok=True)
        try:
            d.mkdir()
            return d
        except FileExistsError:
            i += 1


def atomic_write(path: Path, write) -> None:
    """Call ``write(tmp_path)``, then rename the result to ``path``.

    A crash leaves either the old file or none, never a truncated one: readers
    (and a later load) only ever see complete files."""
    path = Path(path)
    # a name of its own: another process may be writing the same file
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp")
    try:
        write(tmp)
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_save(obj: Any, path: Path) -> None:
    """``torch.save`` through `atomic_write`."""
    import torch

    atomic_write(path, lambda tmp: torch.save(obj, tmp))


def os_lock(f, on: bool) -> bool:
    """Take or release the operating system's lock on an open file; False if someone else has it.

    The system releases it when a process dies, so a killed process never blocks the others."""
    if sys.platform == "win32":
        import msvcrt

        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK if on else msvcrt.LK_UNLCK, 1)
        except OSError:
            return False
        return True
    import fcntl

    try:
        fcntl.flock(f, (fcntl.LOCK_EX | fcntl.LOCK_NB) if on else fcntl.LOCK_UN)
    except BlockingIOError:
        return False
    return True


class UntrustedFileError(RuntimeError):
    pass


class UnsupportedFormatError(ValueError):
    """The run was written in an on-disk format this version can't read."""


def safe_load(path, trust: bool = False):
    """torch.load restricted to tensors and plain containers.

    A full unpickle can run arbitrary code from a malicious file, so it needs
    ``trust=True``: only for files you (or software you trust) wrote."""
    import pickle

    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as e:
        if not trust:
            raise UntrustedFileError(
                f"{path} contains Python objects other than tensors and plain containers. Loading it "
                "would run code stored in the file. If you created it (or trust its source), pass "
                f"trust=True (CLI: --trust). Details: {str(e).splitlines()[0]}"
            ) from None
        return torch.load(path, map_location="cpu", weights_only=False)


def json_safe(obj: Any) -> Any:
    """`obj` with every non-finite float (NaN, ±inf) replaced by None, so that
    ``json.dumps(..., allow_nan=False)`` succeeds and strict parsers accept it."""
    import math

    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def strict_json(obj: Any, indent: int | None = None) -> str:
    """`obj` as JSON that any parser reads: NaN and ±inf, which JSON does not have, become null."""
    try:
        return json.dumps(obj, indent=indent, default=_json_default, allow_nan=False)
    except ValueError:
        plain = json.loads(json.dumps(obj, default=_json_default))
        return json.dumps(json_safe(plain), indent=indent, allow_nan=False)


FROZEN_BASE = "frozen-base.pt"


def tensor_digest(t) -> str:
    """SHA-256 of a tensor's dtype, shape and bytes (device and strides ignored)."""
    import hashlib

    import torch

    h = hashlib.sha256(f"{t.dtype}|{tuple(t.shape)}|".encode())
    if t.numel():
        h.update(t.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class SnapshotIntegrityError(RuntimeError):
    """A snapshot's frozen base weights are missing or do not match their digests."""


def capture_rng_state() -> dict:
    """RNG state of torch, CUDA, Python and NumPy, as tensors and plain values."""
    import random

    import torch

    rng = {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "python": random.getstate(),
    }
    name, keys, pos, has_gauss, cached = np.random.get_state()
    rng["numpy"] = (name, torch.from_numpy(keys.astype(np.int64)), int(pos), int(has_gauss), float(cached))
    return rng


def restore_rng_state(rng: dict) -> None:
    import random

    import torch

    torch.set_rng_state(rng["torch"])
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    if rng.get("python") is not None:
        v, internal, gauss = rng["python"]
        random.setstate((v, tuple(internal), gauss))
    if rng.get("numpy") is not None:
        name, keys, pos, has_gauss, cached = rng["numpy"]
        keys = keys.numpy() if hasattr(keys, "numpy") else np.asarray(keys)
        np.random.set_state((name, keys.astype(np.uint32), int(pos), int(has_gauss), float(cached)))


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


@dataclass
class TensorInfo:
    id: int
    name: str
    kind: str
    module: str
    module_type: str
    order: int
    shape: list[int] = field(default_factory=list)
    dtype: str | None = None

    @classmethod
    def read(cls, entry: dict) -> TensorInfo:
        """From an entry of tensors.json. A key that a later version added is ignored."""
        return cls(**{k: v for k, v in entry.items() if k in cls.__dataclass_fields__})


def _read_parts(folder: Path) -> pa.Table | None:
    files = sorted(folder.glob("*.parquet")) if folder.exists() else []
    if not files:
        return None
    return pa.concat_tables([pq.read_table(f) for f in files])


def _in_saved_order(model, opts: list, saved: list[list[str]]) -> list:
    """The optimizers in the order of the snapshot, found by the names of their parameters."""
    names = {id(p): n for n, p in model.named_parameters()}
    left = [(o, [names.get(id(p), "?") for g in o.param_groups for p in g["params"]]) for o in opts]
    out = []
    for want in saved:
        i = next((i for i, (_, have) in enumerate(left) if have == want), None)
        if i is None:
            return opts  # other names than in the run: by position, as given
        out.append(left.pop(i)[0])
    return out + [o for o, _ in left]


def _finish_iteration(step: int, unfinished: dict, state: dict, saved: dict) -> None:
    """The run ended before its loop called scheduler.step(): do that now, or say that it may be missing."""
    unknown = list(unfinished.get("unknown", ()))
    done = []
    for k, n in unfinished.get("missing", {}).items():
        if k not in state:
            unknown.append(k)
            continue
        try:
            for _ in range(n):
                state[k].step()
            done.append(k)
        except Exception:  # step() wants an argument (ReduceLROnPlateau), or its schedule is over
            state[k].load_state_dict(saved[k])
            unknown.append(k)
    said = []
    if done:
        said.append(
            f"{', '.join(done)} had not made the step that followed every optimizer step before; it is made now, so do "
            "not call scheduler.step() for it again. If your loop would not have made it this time, load an older "
            "snapshot"
        )
    if unknown:
        said.append(
            f"nothing tells whether your loop was about to change {', '.join(unknown)} (scheduler.step(), "
            "scaler.update(), ...). If it was, do that once before you train on, or load an older snapshot"
        )
    warnings.warn(f"the run ended early, it seems, right after optimizer step {step}: {'; '.join(said)}", stacklevel=3)


def _rates_from_schedulers(step: int, optimizers, state: dict, saved: dict) -> None:
    """Snapshots written before the sidecar kept ``param_groups``: put the learning rates back
    from the schedulers' own states, and warn about what those do not say."""
    left = {k for k, v in saved.items() if isinstance(v, dict) and v.get("_last_lr")}
    for o in optimizers:
        mine = {k: obj for k, obj in state.items() if k in left and getattr(obj, "optimizer", None) is o}
        left -= mine.keys()
        rates = [list(saved[k]["_last_lr"]) for k in mine]
        if not rates:
            continue
        if any(r != rates[0] for r in rates) or len(rates[0]) != len(o.param_groups):
            warnings.warn(
                f"snapshot {step} was written by an older version, and its schedulers {sorted(mine)} do not agree "
                "on the learning rate: set it yourself before you train on",
                stacklevel=4,
            )
            continue
        for g, lr in zip(o.param_groups, rates[0]):
            g["lr"] = lr
        if any(getattr(obj, "cycle_momentum", False) for obj in mine.values()):
            warnings.warn(
                f"snapshot {step} was written by an older version: its learning rate is restored, but the momentum "
                "that the scheduler sets is that of the step before, so the first step differs from the original run",
                stacklevel=4,
            )
    if left and not any(
        [g["lr"] for g in o.param_groups] == list(saved[k]["_last_lr"]) for o in optimizers for k in left
    ):
        warnings.warn(
            f"snapshot {step} was written by an older version: the learning rate loaded is that of the step before. "
            f"Pass the schedulers {sorted(left)} in state= to restore the right one",
            stacklevel=4,
        )


class Run:
    """Read-only view of a run directory. Loads everything into numpy.

    Stat rows are kept sorted by (tensor, step), with an offset per tensor, so
    `series()` is a slice and does not scan the whole table.
    """

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        # analyze() hands detectors the run truncated at the first NaN; .full is the whole run
        self.full: Run = self
        if not (self.path / "meta.json").exists():
            raise FileNotFoundError(f"not a NeuralSurgeon run: {self.path}")
        self.meta: dict = json.loads((self.path / "meta.json").read_text())
        version = self.meta.get("format_version", 1)  # runs from before the field existed are v1
        if not isinstance(version, int) or isinstance(version, bool) or not 1 <= version <= FORMAT_VERSION:
            raise UnsupportedFormatError(
                f"{self.path} uses run format {version!r}; this NeuralSurgeon reads formats 1 to "
                f"{FORMAT_VERSION}. Upgrade NeuralSurgeon to open it."
            )
        tinfo = json.loads((self.path / "tensors.json").read_text()) if (self.path / "tensors.json").exists() else []
        self.tensors: list[TensorInfo] = [TensorInfo.read(t) for t in tinfo]
        self._by_key = {(t.name, t.kind): t for t in self.tensors}

        st = _read_parts(self.path / "stats")
        self.undescribed_rows = 0
        if st is None:
            self.steps_col = np.zeros(0, np.int32)
            self.tensor_col = np.zeros(0, np.int32)
            self.stat_cols = {n: np.zeros(0, np.float32) for n in STAT_NAMES}
        else:
            self.steps_col = st.column("step").to_numpy()
            self.tensor_col = st.column("tensor").to_numpy()
            # A stat added after this run was written reads as NaN, so older runs keep opening.
            have = set(st.column_names)
            nan = np.full(st.num_rows, np.nan, np.float32)
            self.stat_cols = {n: st.column(n).to_numpy(zero_copy_only=False) if n in have else nan for n in STAT_NAMES}
            # A live run's statistics can reach disk before tensors.json lists a new
            # tensor; leave those rows out until it does, so readers never index past it.
            known = self.tensor_col < len(self.tensors)
            self.undescribed_rows = int((~known).sum())
            if self.undescribed_rows:
                self.steps_col, self.tensor_col = self.steps_col[known], self.tensor_col[known]
                self.stat_cols = {n: v[known] for n, v in self.stat_cols.items()}
            order = np.lexsort((self.steps_col, self.tensor_col))  # stable: same-step rows keep write order
            if np.any(order != np.arange(len(order))):
                self.steps_col, self.tensor_col = self.steps_col[order], self.tensor_col[order]
                self.stat_cols = {n: v[order] for n, v in self.stat_cols.items()}
        self._index()

        sc = _read_parts(self.path / "scalars")
        self.scalars: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if sc is not None:
            steps = sc.column("step").to_numpy()
            keys = np.array(sc.column("key").to_pylist())
            vals = sc.column("value").to_numpy()
            for k in np.unique(keys):
                m = keys == k
                order = np.argsort(steps[m], kind="stable")
                self.scalars[str(k)] = (steps[m][order], vals[m][order])

        self.events: list[dict] = []
        ev = self.path / "events.jsonl"
        if ev.exists():
            lines = ev.read_text().splitlines()
            for i, line in enumerate(lines):
                if not line.strip():
                    continue
                try:
                    self.events.append(json.loads(line))
                except json.JSONDecodeError:
                    # a crash mid-write leaves a torn last line; anything else is corruption
                    if i != len(lines) - 1:
                        raise
                    warnings.warn(f"{ev}: ignoring an incomplete last line", stacklevel=2)

        self._hist_table = None

    def _index(self) -> None:
        """Offsets of each tensor's rows in the (tensor, step)-sorted columns."""
        n = max(len(self.tensors), int(np.max(self.tensor_col)) + 1 if len(self.tensor_col) else 0)
        self._offsets = np.searchsorted(self.tensor_col, np.arange(n + 1))

    def _rows(self, tid: int) -> slice:
        if tid + 1 >= len(self._offsets):
            return slice(0, 0)
        return slice(int(self._offsets[tid]), int(self._offsets[tid + 1]))

    # -- basic accessors -----------------------------------------------------
    @property
    def name(self) -> str:
        """Run name from meta.json, else the directory name."""
        return self.meta.get("name", self.path.name)

    @property
    def num_steps(self) -> int:
        """Number of recorded steps (last recorded step + 1)."""
        return int(np.max(self.steps_col)) + 1 if len(self.steps_col) else int(self.meta.get("steps", 0))

    # A parameter name has several rows (grad, weight, update, opt) and a module
    # name has two (act, act_grad). Without `kind`, the first of these is used.
    _KIND_PREF = ("act", "grad", "weight", "update", "opt", "act_grad")

    def tensor(self, name_or_id: str | int, kind: str | None = None) -> TensorInfo:
        """Look up a tensor by id or name.

        A name can have several kinds (grad, weight, update, opt, act, act_grad);
        pass `kind` to choose one, otherwise the first available kind is used.
        Raises KeyError if nothing matches.
        """
        if isinstance(name_or_id, (int, np.integer)):
            return self.tensors[int(name_or_id)]
        if kind is not None:
            return self._by_key[(name_or_id, kind)]
        for k in self._KIND_PREF:
            t = self._by_key.get((name_or_id, k))
            if t is not None:
                return t
        raise KeyError(name_or_id)

    def tensors_of_kind(self, kind: str) -> list[TensorInfo]:
        """All tensors of one kind, in model order."""
        return sorted((t for t in self.tensors if t.kind == kind), key=lambda t: t.order)

    def series(self, tensor: str | int, stat: str, kind: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """`(steps, values)` of one statistic for one tensor, sorted by step.

        `stat` is a name from `STAT_NAMES`, e.g. "rms" or "absmax".
        """
        rows = self._rows(self.tensor(tensor, kind).id)
        return self.steps_col[rows].copy(), self.stat_cols[stat][rows].copy()

    def matrix(self, kind: str, stat: str) -> tuple[list[TensorInfo], np.ndarray, np.ndarray]:
        """(tensors, steps, values[tensor, step]) with NaN where not recorded."""
        ts = self.tensors_of_kind(kind)
        if not ts:
            return ts, np.zeros(0, np.int32), np.zeros((0, 0), np.float32)
        ids = np.array([t.id for t in ts])
        row_of = np.full(len(self.tensors), -1)
        row_of[ids] = np.arange(len(ids))
        m = np.isin(self.tensor_col, ids)
        steps = np.unique(self.steps_col[m])
        col_of = {s: i for i, s in enumerate(steps)}
        mat = np.full((len(ts), len(steps)), np.nan, np.float32)
        rows = row_of[self.tensor_col[m]]
        cols = np.searchsorted(steps, self.steps_col[m])
        mat[rows, cols] = self.stat_cols[stat][m]
        del col_of
        return ts, steps, mat

    def scalar(self, key: str) -> tuple[np.ndarray, np.ndarray]:
        """`(steps, values)` of a logged scalar such as "loss" or "lr"; empty arrays if never logged."""
        return self.scalars.get(key, (np.zeros(0, np.int32), np.zeros(0)))

    def hist(self, tensor: str | int, step: int | None = None, kind: str | None = None) -> dict:
        """Log-magnitude histograms of a tensor: `{"edges", "steps", "counts"}`.

        With `step`, only the last histogram recorded at or before that step is returned.
        """
        if self._hist_table is None:
            self._hist_table = _read_parts(self.path / "hist")
        t = self._hist_table
        tid = self.tensor(tensor, kind).id
        if t is None:
            return {"edges": hist_edges(), "steps": [], "counts": []}
        tens = t.column("tensor").to_numpy()
        steps = t.column("step").to_numpy()
        m = np.nonzero(tens == tid)[0]
        if step is not None and len(m):
            # nearest sampled step at or before `step`
            cand = m[steps[m] <= step]
            m = cand[-1:] if len(cand) else m[:1]
        counts = t.column("counts").take(pa.array(m)).to_pylist()
        return {"edges": hist_edges(), "steps": steps[m].tolist(), "counts": counts}

    def amp_skipped_steps(self) -> np.ndarray:
        """Steps a GradScaler skipped because it found inf/NaN gradients."""
        s, v = self.scalar("amp/skipped")
        return s[v > 0]

    def nonfinite_rows(self) -> np.ndarray:
        """Boolean mask of stat rows with NaN/Inf values that point to a problem.

        Gradients on steps a GradScaler skipped are left out: finding inf/NaN in
        scaled gradients and skipping the step is how loss scaling works.
        """
        bad = self.stat_cols["frac_nonfinite"] > 0
        skipped = self.amp_skipped_steps()
        if len(skipped) and bad.any():
            grad_ids = [t.id for t in self.tensors if t.kind in ("grad", "act_grad")]
            bad &= ~(np.isin(self.steps_col, skipped) & np.isin(self.tensor_col, grad_ids))
        return bad

    def first_nonfinite_step(self) -> int | None:
        """First step with a NaN/Inf in any tensor or in the loss (see `nonfinite_rows`)."""
        cands = []
        bad = self.nonfinite_rows()
        if bad.any():
            cands.append(int(np.min(self.steps_col[bad])))
        ls, lv = self.scalar("loss")
        if len(lv) and not np.isfinite(lv).all():
            cands.append(int(ls[~np.isfinite(lv)].min()))
        return min(cands) if cands else None

    def until(self, step: int) -> Run:
        """A copy holding only steps before `step` (used to ignore the
        aftermath of a NaN when diagnosing other problems)."""
        import copy

        r = copy.copy(self)
        m = self.steps_col < step
        r.steps_col, r.tensor_col = self.steps_col[m], self.tensor_col[m]
        r.stat_cols = {k: v[m] for k, v in self.stat_cols.items()}
        r.scalars = {k: (s[s < step], v[s < step]) for k, (s, v) in self.scalars.items()}
        r._index()  # masking keeps the (tensor, step) order
        return r

    def label(self, tensor: str | int) -> str:
        """Display label: the tensor name, with its module type when known."""
        t = self.tensor(tensor)
        return f"{t.name} ({t.module_type})" if t.module_type and t.module_type != "param" else t.name

    def snapshots(self) -> list[int]:
        """Steps that have a saved snapshot, ascending."""
        d = self.path / "snapshots"
        return sorted(int(f.stem.split("-")[1]) for f in d.glob("step-*.pt")) if d.exists() else []

    def _frozen_base(self, trust: bool = False) -> dict:
        """The run's frozen base tensors, verified against their digests once per file version."""
        f = self.path / "snapshots" / FROZEN_BASE
        if not f.exists():
            raise SnapshotIntegrityError(f"{f} is missing: the snapshots of this run reference it")
        key = f.stat().st_mtime_ns
        cached = getattr(self, "_frozen_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        base = safe_load(f, trust=trust)
        bad = [k for k, t in base["tensors"].items() if tensor_digest(t) != base["digests"].get(k)]
        if bad:
            raise SnapshotIntegrityError(f"{f}: {len(bad)} tensor(s) do not match their digests, e.g. {bad[0]!r}")
        self._frozen_cache = (key, base)
        return base

    def snapshot_model_state(self, step: int | None = None, trust: bool = False, snap: dict | None = None) -> dict:
        """The complete model state dict of a snapshot.

        Snapshots of runs with frozen parameters (LoRA and other adapters) keep
        those parameters once, in ``snapshots/frozen-base.pt``, and refer to them
        by SHA-256; this merges them back in, after checking the digests."""
        if snap is None:
            snap = safe_load(self.snapshot_path(step), trust=trust)
        ref = snap.get("frozen_base")
        if not ref:
            return dict(snap["model"])
        base = self._frozen_base(trust)
        state = dict(snap["model"])
        for k, d in ref["digests"].items():
            if base["digests"].get(k) != d:
                raise SnapshotIntegrityError(
                    f"snapshot step {snap.get('step')}: frozen tensor {k!r} has digest {d[:12]}…, "
                    f"the frozen base has {str(base['digests'].get(k))[:12]}…"
                )
            state[k] = base["tensors"][k]
        return state

    def snapshot_path(self, step: int | None = None) -> Path:
        """File of the snapshot at `step` (latest at or before it; latest overall if None)."""
        steps = self.snapshots()
        if not steps:
            raise FileNotFoundError(f"no snapshots in {self.path}")
        cand = [s for s in steps if step is None or s <= step]
        return self.path / "snapshots" / f"step-{(cand[-1] if cand else steps[0]):07d}.pt"

    def load_snapshot(
        self,
        step: int | None = None,
        model=None,
        optimizers=None,
        restore_rng: bool = True,
        state: dict | None = None,
        trust: bool = False,
    ) -> dict:
        """Load the snapshot at `step` (or the latest one at or before it) into
        `model` / `optimizers` / the objects in `state` (schedulers, AMP
        scalers, anything with ``load_state_dict``). Returns the raw snapshot.

        The optimizers get the learning rate, momentum and other group settings
        that the next step of the run used, as a scheduler registered with
        ``inspect(state=)`` had left them.

        With several optimizers, pass all of them, with the model or in the
        order given to ``inspect``. There is a warning when the snapshot may not be that of a
        whole iteration: the optimizers did not step in the same order every
        time, an iteration may have gone on with a backward pass after the last
        step, or an older version wrote it.

        If the run ended early, between ``optimizer.step()`` and
        ``scheduler.step()`` (``stop``, ``max_steps``, an error), the missing step
        of a scheduler that stepped after every optimizer step is made here, with
        a warning. For other objects in `state` there is only the warning.

        Snapshots load with ``torch.load(weights_only=True)``; ``trust=True``
        allows full unpickling, for snapshots written by older versions."""
        steps = self.snapshots()
        if not steps:
            raise FileNotFoundError(f"no snapshots in {self.path} (pass snapshot_every= to inspect())")
        cand = [s for s in steps if step is None or s <= step] or steps[:1]
        s = cand[-1]
        if state:
            # Scheduler/scaler state goes to a sidecar written one step after the
            # snapshot; if the run died in between, use the newest complete one.
            done = [c for c in cand if (self.path / "snapshots" / f"state-{c:07d}.pt").exists()]
            if done and done[-1] != s:
                warnings.warn(
                    f"snapshot {s} has no saved scheduler/scaler state (the run stopped before it was "
                    f"written); using snapshot {done[-1]}",
                    stacklevel=2,
                )
                s = done[-1]
        snap = safe_load(self.path / "snapshots" / f"step-{s:07d}.pt", trust=trust)
        side = self._snapshot_sidecar(s, trust, needed=bool(state))
        if model is not None:
            model.load_state_dict(self.snapshot_model_state(snap=snap, trust=trust))
        opts = [] if optimizers is None else [optimizers] if hasattr(optimizers, "param_groups") else list(optimizers)
        if model is not None and snap.get("optimizer_params"):
            opts = _in_saved_order(model, opts, snap["optimizer_params"])
        if model is not None or opts:
            self._warn_about_optimizers(s, snap, side, len(opts))
        # The snapshot is written inside optimizer.step(), before scheduler.step(): its rates are
        # those of the step just done. The sidecar has the ones the next step used.
        groups = side.get("param_groups")
        for i, (o, st) in enumerate(zip(opts, snap["optimizers"])):
            if groups is not None and i < len(groups):
                merged = [{**g, **later} for g, later in zip(st["param_groups"], groups[i])]
                st = {**st, "param_groups": merged + st["param_groups"][len(merged) :]}
            o.load_state_dict(st)
        for i, grads in side.get("grads", snap.get("grads", {})).items():  # what the next backward pass added to
            if i < len(opts):
                for j, p in enumerate(p for g in opts[i].param_groups for p in g["params"]):
                    p.grad = grads[j].to(p.device, copy=True) if j in grads else None
        saved = {**(snap.get("state") or {}), **side.get("state", {})}
        if state:
            missing = [k for k in state if k not in saved]
            if missing:
                raise KeyError(f"snapshot step {s} has no state for {missing} (saved: {sorted(saved)})")
            for k, obj in state.items():
                obj.load_state_dict(saved[k])
        if side.get("unfinished") and (state or opts):
            _finish_iteration(s, side["unfinished"], state or {}, saved)
        if groups is None and opts:
            _rates_from_schedulers(s, opts, state or {}, saved)
        if restore_rng:
            restore_rng_state(snap["rng"])
        return snap

    def _warn_about_optimizers(self, step: int, snap: dict, side: dict, given: int) -> None:
        """Say it when going on from this snapshot may differ from the run because of its optimizers."""
        said = []
        kinds = sorted({str(e.get("optimizer")) for e in self.events if e.get("type") == "unlisted_optimizer"})
        if kinds:
            said.append(
                f"the run was recorded without its optimizer {', '.join(kinds)}, whose state is not in the "
                "snapshot and whose last step may be missing: pass every optimizer to inspect()"
            )
        saved = len(snap["optimizers"])
        if given and given != saved:
            said.append(f"it holds the state of {saved} optimizer(s), and {given} were given")
        known = side.get("iteration") or snap.get("iteration")
        differs = any(e.get("type") == "optimizer_order" for e in self.events)
        if saved > 1 and known is None:
            said.append(
                "an older version wrote it when the first optimizer had stepped, so the weights and the state of "
                "the others may be those of the step before"
            )
        elif known is not None and not (known["sure"] or (known["complete"] and not differs)):
            after = ", ".join(map(str, known["after"])) or "none"
            said.append(
                "the optimizers did not step in the same order in every iteration, or the run stopped within this "
                f"one. The snapshot has the steps up to the next one of the first optimizer (others: {after}): it is "
                "exact if your loop steps them after the first optimizer, and has a step too many if before it"
            )
        if saved > 1 and known is not None:
            grads = known.get("grads", True)
            if grads is False or (grads is None and any(e.get("type") == "backward_passes" for e in self.events)):
                said.append(
                    "nothing tells whether the backward passes that followed the last step of an optimizer ended this "
                    "iteration or began the next, or which gradients were left over. If they ended it, the gradients "
                    "that an optimizer adds up over several iterations, the random state and the buffers are not "
                    "those of its end"
                )
        if said:
            warnings.warn(f"snapshot {step} may not continue the run exactly: {'; '.join(said)}", stacklevel=3)

    def _snapshot_sidecar(self, step: int, trust: bool, needed: bool) -> dict:
        """What was written one step after snapshot `step` (see `load_snapshot`), or {}."""
        f = self.path / "snapshots" / f"state-{step:07d}.pt"
        if not f.exists():
            return {}
        try:
            return safe_load(f, trust=trust)
        except UntrustedFileError as e:
            if needed:
                raise
            warnings.warn(f"the learning rate may be that of the step before: {e}", stacklevel=3)
            return {}

    def blackbox(self, trust: bool = False) -> dict | None:
        """The inputs saved when the run first went non-finite, if any."""
        files = sorted((self.path / "blackbox").glob("*.pt")) if (self.path / "blackbox").exists() else []
        return safe_load(files[0], trust=trust) if files else None

    @property
    def analyzed(self) -> bool:
        """Whether findings were saved; if not, an empty `findings()` does not mean that nothing is wrong."""
        return (self.path / "findings.json").exists()

    def findings(self) -> list[dict]:
        """Findings saved by the last `analyze` (findings.json); empty if none.

        Also empty if the run was not analyzed: see `analyzed`."""
        f = self.path / "findings.json"
        return json.loads(f.read_text()) if f.exists() else []


def list_runs(root: str | os.PathLike) -> list[Path]:
    """Run directories under `root` (or `root` itself if it is a run), newest first.

    Includes ranks of distributed runs and replays.
    """
    root = Path(root)
    if (root / "meta.json").exists():
        return [root]
    if not root.exists():
        return []
    runs = [
        p.parent
        for pat in ("*/meta.json", "*/*/meta.json", "*/replays/*/meta.json", "*/*/replays/*/meta.json")
        for p in root.glob(pat)
    ]
    return sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)
