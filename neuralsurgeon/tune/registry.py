"""A local, content-addressed record store for fine-tuning artifacts.

Records are small JSON files under ``<home>/registry/<kind>/<id>.json``.
``<home>`` is ``$NEURALSURGEON_HOME`` or ``~/.neuralsurgeon``. IDs are derived
from content, so writing the same record twice is a no-op: the first record
(and its ``created_at``) is kept.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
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


class Registry:
    """Content-addressed records of base models and dataset versions.

    ``Registry()`` uses the default home; pass ``root`` (the home directory)
    to keep a project-local registry."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root).expanduser() if root is not None else default_home()
        self._lock = threading.Lock()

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
        with self._lock:
            if path.exists():
                try:
                    return json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass  # unreadable: overwrite with the fresh record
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
        with self._lock:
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
        with self._lock:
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
