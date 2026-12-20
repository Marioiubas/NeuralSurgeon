"""Dataset versioning: a content hash, schema and preview for training data.

The same rows in the same order always give the same version ID, wherever
they came from. One changed row, an added or removed row, or a reordering
gives a new ID. Values are hashed as JSON, so ``"1"`` (CSV) and ``1``
(JSONL) are different data.
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .registry import Registry

PREVIEW_ROWS = 3
PREVIEW_CHARS = 200

_FILE_FORMATS = {
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".json": "json",
    ".csv": "csv",
    ".tsv": "tsv",
}


class DatasetChangedError(RuntimeError):
    """The data no longer matches the version it was recorded as."""


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _jsonable(x: Any) -> Any:
    """Convert numpy/torch scalars and arrays, bytes and tuples to JSON values."""
    if x is None or isinstance(x, (str, bool, int)):
        return x
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return repr(x)  # JSON has no NaN/inf; keep them distinct from null
        return x
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (bytes, bytearray)):
        return {"__bytes__": bytes(x).hex()}
    tolist = getattr(x, "tolist", None)  # numpy arrays/scalars, torch tensors
    if callable(tolist):
        return _jsonable(tolist())
    item = getattr(x, "item", None)
    if callable(item):
        return _jsonable(item())
    raise TypeError(f"cannot version a value of type {type(x).__name__}")


def _canonical(row: dict) -> bytes:
    return json.dumps(_jsonable(row), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _type_name(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "str"
    if isinstance(v, list):
        return "list"
    if isinstance(v, dict):
        return "dict"
    return type(v).__name__


def _short(v: Any) -> Any:
    if isinstance(v, str) and len(v) > PREVIEW_CHARS:
        return v[:PREVIEW_CHARS] + "…"
    if isinstance(v, dict):
        return {k: _short(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_short(x) for x in v[:20]] + (["…"] if len(v) > 20 else [])
    return v


class _Hasher:
    def __init__(self) -> None:
        self.h = hashlib.sha256()
        self.rows = 0
        self.schema: dict[str, set[str]] = {}
        self.preview: list[dict] = []

    def add(self, row: Any) -> None:
        if not isinstance(row, dict):
            raise TypeError(f"row {self.rows} is a {type(row).__name__}; each row must be a dict (a JSON object)")
        b = _canonical(row)
        self.h.update(len(b).to_bytes(8, "big"))
        self.h.update(b)
        clean = json.loads(b)
        for k, v in clean.items():
            self.schema.setdefault(k, set()).add(_type_name(v))
        if len(self.preview) < PREVIEW_ROWS:
            self.preview.append(_short(clean))
        self.rows += 1

    def digest(self) -> str:
        return self.h.hexdigest()


# ---------------------------------------------------------------- readers


def _read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except ValueError as e:
                raise ValueError(f"{path}:{n}: not valid JSON ({e})") from None


def _read_json(path: Path) -> Iterator[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON list of objects; use .jsonl for one object per line")
    yield from data


def _read_csv(path: Path, delimiter: str) -> Iterator[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f, delimiter=delimiter)


def _file_rows(path: Path, fmt: str) -> Iterator[dict]:
    if fmt == "jsonl":
        return _read_jsonl(path)
    if fmt == "json":
        return _read_json(path)
    return _read_csv(path, "\t" if fmt == "tsv" else ",")


def _need_datasets():
    try:
        import datasets
    except ImportError:
        raise ImportError(
            'Hugging Face datasets need the "datasets" package: pip install "neuralsurgeon[finetune]"'
        ) from None
    return datasets


def _hub_dataset_sha(name: str, revision: str | None) -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().dataset_info(name, revision=revision).sha
    except Exception:
        return None


# ---------------------------------------------------------------- version


@dataclass
class DatasetVersion:
    """One immutable version of a dataset.

    ``id`` is ``"ds_"`` plus the first 16 hex digits of ``content_hash``.
    Use ``iter_rows()`` to read the data back; it raises
    ``DatasetChangedError`` if the source no longer matches this version."""

    id: str
    content_hash: str
    rows: int
    schema: dict[str, list[str]]
    preview: list[dict]
    source: str
    format: str
    split: str | None = None
    revision: str | None = None
    tokenizer_hash: str | None = None
    created_at: str = field(default_factory=_now)
    _rows: Any = field(default=None, repr=False, compare=False)
    _hf: Any = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("_rows")
        d.pop("_hf")
        d["kind"] = "dataset"
        return d

    @classmethod
    def from_dict(cls, d: dict) -> DatasetVersion:
        names = {f for f in cls.__dataclass_fields__ if not f.startswith("_")}
        return cls(**{k: v for k, v in d.items() if k in names})

    def _source_rows(self) -> Iterator[dict]:
        if self._rows is not None:
            return iter(self._rows)
        if self._hf is not None:
            return iter(self._hf)
        if self.format in _FILE_FORMATS.values():
            return _file_rows(Path(self.source), self.format)
        if self.format == "hf-hub":
            ds = _need_datasets().load_dataset(
                self.source, split=self.split or "train", streaming=True, revision=self.revision
            )
            return iter(ds)
        raise DatasetChangedError(
            f"the rows of {self.id} ({self.format} from {self.source}) are not available in this process"
        )

    def iter_rows(self, verify: bool = True) -> Iterator[dict]:
        """Yield the rows. With ``verify`` (default), hash them on the way and
        raise ``DatasetChangedError`` at the end if they differ from this version."""
        h = _Hasher()
        for row in self._source_rows():
            if verify:
                h.add(row)
            yield row
        if verify and h.digest() != self.content_hash:
            raise DatasetChangedError(
                f"{self.source} changed since version {self.id} was recorded "
                f"({h.rows} rows now, {self.rows} then); record a new version with ns.tune.dataset()"
            )

    def verify(self) -> bool:
        """True if the source still holds exactly this version's rows."""
        try:
            for _ in self.iter_rows(verify=True):
                pass
        except (DatasetChangedError, FileNotFoundError):
            return False
        return True


def dataset(
    source: str | Path | Iterable[dict] | Any,
    *,
    split: str | None = None,
    revision: str | None = None,
    tokenizer: Any = None,
    register: bool = True,
    registry: Registry | None = None,
) -> DatasetVersion:
    """Version a dataset: hash every row and record schema, row count and a preview.

    ``source`` is a ``.jsonl``/``.ndjson``, ``.json`` (a list of objects),
    ``.csv`` or ``.tsv`` file; a list of dicts; a Hugging Face
    ``datasets.Dataset``; or a Hugging Face hub dataset name (needs the
    ``finetune`` extra; ``split`` defaults to ``"train"``).

    ``tokenizer`` (optional) records which tokenizer the data is meant for,
    as ``tokenizer_hash``; it does not change the version ID. With
    ``register`` (default), the version is saved to the local registry
    (``registry`` or ``$NEURALSURGEON_HOME``)."""
    h = _Hasher()
    keep_rows = None
    hf_obj = None
    if isinstance(source, (str, Path)) and Path(source).is_file():
        path = Path(source).resolve()
        fmt = _FILE_FORMATS.get(path.suffix.lower())
        if fmt is None:
            raise ValueError(f"{path}: unsupported file type; use one of {sorted(_FILE_FORMATS)}")
        for row in _file_rows(path, fmt):
            h.add(row)
        src = str(path)
    elif isinstance(source, (str, Path)):
        name = str(source)
        if Path(name).suffix.lower() in _FILE_FORMATS or Path(name).exists():
            raise FileNotFoundError(f"{name}: no such data file")
        ds = _need_datasets().load_dataset(name, split=split or "train", streaming=True, revision=revision)
        for row in ds:
            h.add(row)
        fmt, src, split = "hf-hub", name, split or "train"
        revision = revision if revision and len(revision) == 40 else _hub_dataset_sha(name, revision) or revision
    elif type(source).__module__.startswith("datasets.") and hasattr(source, "features"):
        for row in source:
            h.add(row)
        fmt, src, hf_obj = "hf-object", f"<datasets.{type(source).__name__}>", source
        revision = revision or getattr(source, "_fingerprint", None)
    elif isinstance(source, Iterable) and not isinstance(source, (dict, bytes)):
        keep_rows = list(source)
        for item in keep_rows:
            h.add(item)
        fmt, src = "memory", "<memory>"
    else:
        raise TypeError(f"cannot version a {type(source).__name__}; pass a file path, a list of dicts or a dataset")

    if h.rows == 0:
        raise ValueError(f"{src}: the dataset is empty")

    from .base import tokenizer_hash

    digest = h.digest()
    v = DatasetVersion(
        id="ds_" + digest[:16],
        content_hash=digest,
        rows=h.rows,
        schema={k: sorted(t) for k, t in sorted(h.schema.items())},
        preview=h.preview,
        source=src,
        format=fmt,
        split=split,
        revision=revision,
        tokenizer_hash=tokenizer_hash(tokenizer) if tokenizer is not None else None,
        _rows=keep_rows,
        _hf=hf_obj,
    )
    if register:
        stored = (registry or Registry()).put("datasets", v.to_dict())
        v.created_at = stored.get("created_at", v.created_at)
    return v


def load_dataset_version(id: str, registry: Registry | None = None) -> DatasetVersion:
    """Look up a recorded dataset version by ID."""
    rec = (registry or Registry()).get("datasets", id)
    if rec is None:
        raise KeyError(f"no dataset version {id!r} in the registry")
    return DatasetVersion.from_dict(rec)
