"""A local, content-addressed record store for fine-tuning artifacts.

Records are small JSON files under ``<home>/registry/<kind>/<id>.json``.
``<home>`` is ``$NEURALSURGEON_HOME`` or ``~/.neuralsurgeon``. IDs are derived
from content, so writing the same record twice is a no-op: the first record
(and its ``created_at``) is kept.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..store import atomic_write

KINDS = ("datasets", "bases", "adapters")

_CHUNK = 1 << 20


def default_home() -> Path:
    env = os.environ.get("NEURALSURGEON_HOME")
    return Path(env).expanduser() if env else Path.home() / ".neuralsurgeon"


def _write_json(path: Path, obj: Any) -> None:
    def write(tmp: Path) -> None:
        tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")

    atomic_write(path, write)


def _os_lock(f, on: bool) -> bool:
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


class Registry:
    """Content-addressed records of base models and dataset versions.

    ``Registry()`` uses the default home; pass ``root`` (the home directory)
    to keep a project-local registry."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root).expanduser() if root is not None else default_home()
        self._lock = threading.RLock()
        self._depth = 0

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        """Hold the registry for this thread: no other thread or process changes it meanwhile.

        For changes that depend on what is there, such as the next version of a name. May be
        nested. On a file system without locks only the threads of this process are kept out."""
        with self._lock:
            if self._depth:
                self._depth += 1
                try:
                    yield
                finally:
                    self._depth -= 1
                return
            self.root.mkdir(parents=True, exist_ok=True)
            with open(self.root / "registry.lock", "a+b") as f:
                held = True
                try:
                    while not _os_lock(f, True):
                        time.sleep(0.01)
                except OSError:
                    held = False
                self._depth = 1
                try:
                    yield
                finally:
                    self._depth = 0
                    if held:
                        _os_lock(f, False)

    def _path(self, kind: str, id: str) -> Path:
        if kind not in KINDS:
            raise ValueError(f"unknown record kind {kind!r}; expected one of {KINDS}")
        if not id or "/" in id or "\\" in id or id.startswith("."):
            raise ValueError(f"invalid record id {id!r}")
        return self.root / "registry" / kind / f"{id}.json"

    def put(self, kind: str, record: dict) -> dict:
        """Store ``record`` under ``record['id']`` unless it is already there.

        Returns the stored record (the earlier one when it already existed)."""
        path = self._path(kind, record["id"])

        def stored() -> dict | None:
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None  # not there, or unreadable: written with the fresh record

        if (old := stored()) is not None:
            return old
        with self.locked():
            if (old := stored()) is not None:  # another process was first
                return old
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_json(path, record)
        return record

    def get(self, kind: str, id: str) -> dict | None:
        """The record with this ID, or None."""
        path = self._path(kind, id)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def list(self, kind: str) -> list[dict]:
        """Every record of one kind, oldest first."""
        d = self._path(kind, "x").parent
        out = []
        for p in sorted(d.glob("*.json")) if d.is_dir() else []:
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        out.sort(key=lambda r: (r.get("created_at", ""), r.get("id", "")))
        return out

    def file_hash(self, path: str | Path) -> str:
        """SHA-256 of a file's bytes, cached by (path, size, mtime).

        Model weights can be gigabytes; the cache makes re-loading the same
        local model cheap. A changed file has a new size or mtime and is
        hashed again."""
        p = Path(path).resolve()
        st = p.stat()
        key = f"{p}|{st.st_size}|{st.st_mtime_ns}"
        cache_path = self.root / "cache" / "filehash.json"
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}
        if key in cache:
            return cache[key]
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(_CHUNK), b""):
                h.update(chunk)
        digest = h.hexdigest()
        with self.locked():
            try:
                cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cache = {}
            # drop stale entries for this path so the cache does not grow per edit
            prefix = f"{p}|"
            cache = {k: v for k, v in cache.items() if not k.startswith(prefix)}
            cache[key] = digest
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            _write_json(cache_path, cache)
        return digest
