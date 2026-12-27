"""Adapter registry and lineage: save, version, load and export LoRA adapters.

An adapter's ID is ``"ad_"`` plus 16 hex digits of a hash over its weight and
config files and the ID of the base it was trained on. Registering copies the
adapter files into the registry (``<home>/registry/adapter_files/<id>/``), so
an adapter survives deleting its run directory. A ``name`` groups adapters
into versions: the first ``support-bot`` is version 1, the next 2, and so on.

Every record links to its base model, its training (and eval) dataset
versions, its run and the adapter it was trained from, if any: `lineage`
walks those links.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

from .base import BaseModel, load_base
from .registry import Registry

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
# files that make up a saved peft adapter; anything else in the directory is ignored
_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
META_FILE = "neuralsurgeon.json"


class AdapterNotFoundError(KeyError):
    """No adapter with that ID, name or name@version in the registry."""


class AdapterBlockedError(RuntimeError):
    """The adapter's training run had an error-level finding; pass force=True to use it anyway."""


class BaseMismatchError(RuntimeError):
    """The base model found for an adapter is not the one it was trained on."""


def _files(adapter_dir: Path) -> list[Path]:
    files = [adapter_dir / f for f in _ADAPTER_FILES if (adapter_dir / f).is_file()]
    if not any(f.name.startswith("adapter_model") for f in files) or not (adapter_dir / _ADAPTER_FILES[0]).is_file():
        raise FileNotFoundError(f"{adapter_dir}: not a saved adapter (needs adapter_config.json and adapter weights)")
    return files


def adapter_hash(adapter_dir: str | Path, base_id: str, registry: Registry | None = None) -> str:
    """The content hash an adapter's ID is derived from."""
    reg = registry or Registry()
    h = hashlib.sha256(f"base:{base_id}\n".encode())
    for f in _files(Path(adapter_dir)):
        h.update(f.name.encode() + b"\0" + reg.file_hash(f).encode() + b"\n")
    return h.hexdigest()


def _blob_dir(reg: Registry, id: str) -> Path:
    reg._path("adapters", id)  # validates the id
    return reg.root / "registry" / "adapter_files" / id


def register(
    source: Any,
    *,
    name: str | None = None,
    parent: str | None = None,
    registry: Registry | None = None,
) -> dict:
    """Add an adapter to the registry and return its record.

    ``source`` is a `TuneResult` from `lora`, or an adapter directory written
    by `lora` (it holds ``neuralsurgeon.json``). Registering the same adapter
    again returns the existing record (and does not create a new version).
    ``name`` adds it as the next version of that name; ``parent`` overrides
    the adapter it was trained from."""
    reg = registry or Registry()
    adapter_dir = Path(getattr(source, "adapter_dir", source))
    meta_path = adapter_dir / META_FILE
    if not meta_path.is_file():
        raise FileNotFoundError(f"{adapter_dir}: no {META_FILE}; register adapters trained with ns.tune.lora")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if name is not None and not _NAME.match(name):
        raise ValueError(f"invalid adapter name {name!r}: letters, digits, '.', '_' and '-', up to 64 characters")

    digest = adapter_hash(adapter_dir, meta["base_id"], reg)
    id = "ad_" + digest[:16]
    with reg.locked():  # reading the highest version and writing the next is one step
        existing = reg.get("adapters", id)
        if existing is not None:
            return existing

        blob = _blob_dir(reg, id)
        tmp = blob.with_name(blob.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for f in _files(adapter_dir):
            shutil.copy2(f, tmp / f.name)
        shutil.copy2(meta_path, tmp / META_FILE)
        shutil.rmtree(blob, ignore_errors=True)
        tmp.rename(blob)

        version = None
        if name is not None:
            version = 1 + max((r.get("version") or 0 for r in reg.list("adapters") if r.get("name") == name), default=0)
        m = meta.get("meta", {})
        findings = meta.get("findings", [])
        record = {
            "id": id,
            "kind": "adapter",
            "content_hash": digest,
            "name": name,
            "version": version,
            "parent": parent if parent is not None else meta.get("parent_adapter"),
            "base_id": meta["base_id"],
            "base_source": m.get("base_source"),
            "base_revision": m.get("base_revision"),
            "task": m.get("task", "causal-lm"),
            "dataset_id": meta.get("dataset_id"),
            "eval_dataset_id": m.get("eval_dataset_id"),
            "run_path": meta.get("run_path"),
            "files": str(blob),
            "config": meta.get("config", {}),
            "metrics": {
                k: meta.get(k) for k in ("steps", "train_loss", "eval_loss", "best_eval_loss", "best_eval_step")
            },
            "ok": bool(meta.get("ok", True)),
            "findings": [
                {k: f.get(k) for k in ("detector", "severity", "title", "step")}
                for f in findings
                if f.get("severity") in ("warning", "error")
            ],
            "trainable_params": m.get("trainable_params"),
            "label_map": meta.get("label_map"),
        }
        return reg.put("adapters", record)


def list_adapters(name: str | None = None, registry: Registry | None = None) -> list[dict]:
    """Every registered adapter (or every version of one name), oldest first."""
    recs = (registry or Registry()).list("adapters")
    if name is not None:
        recs = sorted((r for r in recs if r.get("name") == name), key=lambda r: r.get("version") or 0)
    return recs


def get(ref: str, registry: Registry | None = None) -> dict:
    """Look up an adapter by ID (``ad_…``), ``name`` (its latest version) or ``name@version``."""
    reg = registry or Registry()
    if ref.startswith("ad_"):
        rec = reg.get("adapters", ref)
        if rec is None:
            raise AdapterNotFoundError(f"no adapter {ref!r} in {reg.root / 'registry'}")
        return rec
    name, _, ver = ref.partition("@")
    versions = list_adapters(name, reg)
    if ver:
        if not ver.isdigit():
            raise ValueError(f"invalid version in {ref!r}; use name@3")
        versions = [r for r in versions if r.get("version") == int(ver)]
    if not versions:
        raise AdapterNotFoundError(f"no adapter named {ref!r} in {reg.root / 'registry'}")
    return versions[-1]


def _check_ok(rec: dict, force: bool) -> None:
    if not rec.get("ok", True) and not force:
        errs = "; ".join(f["title"] for f in rec.get("findings", []) if f.get("severity") == "error")
        raise AdapterBlockedError(
            f"adapter {rec['id']} was trained in a run with errors ({errs}). "
            "Inspect the run first; pass force=True to use it anyway."
        )


def _base_for(rec: dict, base: BaseModel | str | Path | None, device: Any, allow_mismatch: bool) -> BaseModel:
    if base is None:
        src = rec.get("base_source")
        if not src:
            raise BaseMismatchError(f"adapter {rec['id']} does not record where its base came from; pass base=")
        base = load_base(
            src,
            task=rec.get("task", "causal-lm"),
            revision=rec.get("base_revision"),
            device=device,
            num_labels=len(rec["label_map"]) if rec.get("label_map") else None,
        )
    elif not isinstance(base, BaseModel):
        base = load_base(
            base,
            task=rec.get("task", "causal-lm"),
            device=device,
            num_labels=len(rec["label_map"]) if rec.get("label_map") else None,
        )
    if base.id != rec["base_id"] and not allow_mismatch:
        raise BaseMismatchError(
            f"adapter {rec['id']} was trained on base {rec['base_id']}, but the base loaded is {base.id} "
            f"({base.info.source}). Pass the right base, or allow_mismatch=True."
        )
    return base


def load(
    ref: str,
    base: BaseModel | str | Path | None = None,
    *,
    trainable: bool = False,
    device: Any = None,
    force: bool = False,
    allow_mismatch: bool = False,
    registry: Registry | None = None,
) -> tuple[Any, BaseModel, dict]:
    """Load a registered adapter onto its base model.

    Returns ``(model, base, record)``, where ``model`` is a peft model ready
    for inference (or further training with ``trainable=True``). Without
    ``base``, the base is loaded from where the adapter's record says it came
    from, and its ID must match the one the adapter was trained on."""
    from .lora import _need_peft

    peft = _need_peft()
    rec = get(ref, registry)
    _check_ok(rec, force)
    b = _base_for(rec, base, device, allow_mismatch)
    model = peft.PeftModel.from_pretrained(b.model, rec["files"], is_trainable=trainable)
    if device is not None:
        model = model.to(device)
    return model, b, rec


def export(
    ref: str,
    out: str | Path,
    *,
    merged: bool = False,
    base: BaseModel | str | Path | None = None,
    force: bool = False,
    registry: Registry | None = None,
) -> Path:
    """Write an adapter somewhere it can be shipped.

    By default this is a peft adapter directory (load it with
    ``PeftModel.from_pretrained``). With ``merged=True``, the adapter is merged
    into its base and the result is saved as a full model in safetensors,
    with its tokenizer, loadable with ``AutoModel*.from_pretrained`` and no
    peft. Either way a ``neuralsurgeon.json`` with the adapter's lineage is
    included. Adapters whose run had errors need ``force=True``."""
    reg = registry or Registry()
    rec = get(ref, reg)
    _check_ok(rec, force)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    if merged:
        model, b, _ = load(rec["id"], base, force=True, registry=reg)
        full = model.merge_and_unload()
        full.save_pretrained(out, safe_serialization=True)
        b.tokenizer.save_pretrained(out)
    else:
        src = Path(rec["files"])
        for f in _files(src):
            shutil.copy2(f, out / f.name)
    info = {"exported_as": "merged-model" if merged else "peft-adapter", "lineage": lineage(rec["id"], reg)}
    (out / META_FILE).write_text(json.dumps(info, indent=1, default=str) + "\n", encoding="utf-8")
    return out


def lineage(ref: str, registry: Registry | None = None) -> dict:
    """Where an adapter came from: its base, datasets, run, the chain of
    adapters it was trained from, and the adapters trained from it.

    Records missing from the registry (for example a base loaded with
    ``register=False``) appear as ``{"id": ..., "missing": True}``."""
    reg = registry or Registry()
    rec = get(ref, reg)

    def rec_or_stub(kind: str, id: str | None) -> dict | None:
        if id is None:
            return None
        return reg.get(kind, id) or {"id": id, "missing": True}

    parents, seen = [], {rec["id"]}
    p = rec.get("parent")
    while p and p not in seen:
        seen.add(p)
        pr = reg.get("adapters", p)
        if pr is None:
            parents.append({"id": p, "missing": True})
            break
        parents.append(pr)
        p = pr.get("parent")
    children = [r for r in reg.list("adapters") if r.get("parent") == rec["id"]]
    return {
        "adapter": rec,
        "base": rec_or_stub("bases", rec.get("base_id")),
        "dataset": rec_or_stub("datasets", rec.get("dataset_id")),
        "eval_dataset": rec_or_stub("datasets", rec.get("eval_dataset_id")),
        "run": rec.get("run_path"),
        "parents": parents,
        "children": children,
    }


def _label(r: dict) -> str:
    if r.get("missing"):
        return f"{r['id']}  (not in the registry)"
    if r.get("kind") == "adapter":
        nm = f"  {r['name']} v{r['version']}" if r.get("name") else ""
        ev = (r.get("metrics") or {}).get("eval_loss")
        evs = f"  eval loss {ev:.4g}" if isinstance(ev, (int, float)) else ""
        return f"{r['id']}{nm}  {'ok' if r.get('ok', True) else 'ERRORS'}{evs}"
    if r.get("kind") == "base":
        pin = (r.get("revision") or (r.get("content_hash") or "")[:12] or "unpinned")[:12]
        return f"{r['id']}  {r['source']} @ {pin}  ({r.get('architecture')}, {r.get('n_params', 0):,} params)"
    if r.get("kind") == "dataset":
        return f"{r['id']}  {r.get('rows')} rows  {r.get('source')}"
    return str(r.get("id"))


def format_lineage(lin: dict) -> str:
    """The lineage as an indented tree, for the terminal."""
    a = lin["adapter"]
    lines = [_label(a)]
    items: list[tuple[str, str]] = [("base", _label(lin["base"]))] if lin.get("base") else []
    if lin.get("dataset"):
        items.append(("data", _label(lin["dataset"])))
    if lin.get("eval_dataset"):
        items.append(("eval", _label(lin["eval_dataset"])))
    if lin.get("run"):
        items.append(("run", str(lin["run"])))
    for f in a.get("findings", []):
        items.append((f["severity"], f"{f['detector']}: {f['title']}"))
    for c in lin.get("children", []):
        items.append(("child", _label(c)))
    for i, p in enumerate(lin.get("parents", [])):
        items.append(("parent" if i == 0 else "  from", _label(p)))
    for i, (k, v) in enumerate(items):
        lines.append(f"{'└─' if i == len(items) - 1 else '├─'} {k:<7} {v}")
    return "\n".join(lines)
