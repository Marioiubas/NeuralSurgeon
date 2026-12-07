"""Training memory: what it is made of, and how it grows with the batch.

The recorder measures, on occasional steps (``memory_every``):

- **params, grads, optimizer**: bytes of the model's parameters, their
  gradients and the optimizer state (Adam moments, ...), shared storage counted once.
- **activations**: bytes autograd saves for backward during the model's
  forward pass, measured exactly with ``torch.autograd.graph.saved_tensors_hooks``
  (parameters excluded; storage shared by views counted once).
- **batch**: the first dimension of the model's first input.
- **peak** and **device_total** on CUDA: ``torch.cuda.max_memory_allocated``
  since the start of the step, and the device's capacity.

The forecast is linear in the batch size:

    memory(B) = params + grads + optimizer + per_sample * B

``per_sample`` is activations / batch. On CUDA it is calibrated to the measured
peak instead ((peak - static) / batch), which folds in temporaries and
allocator overhead. Neither model knows about sequence length changes,
activation checkpointing switched on later, or fragmentation: treat the
largest batch that "fits" as an estimate, and keep a margin.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import torch

from .store import Run

KEYS = ("params", "grads", "optimizer", "activations", "batch", "peak", "device_total")


def _storage_key(t: torch.Tensor):
    try:
        st = t.untyped_storage()
        return (t.device.type, t.device.index, st.data_ptr()), st.nbytes()
    except Exception:  # e.g. tensors without storage (meta, some subclasses)
        return (t.device.type, t.device.index, id(t)), t.numel() * t.element_size()


def tensor_bytes(tensors, seen: set | None = None) -> int:
    seen = set() if seen is None else seen
    total = 0
    for t in tensors:
        if not isinstance(t, torch.Tensor):
            continue
        k, n = _storage_key(t)
        if k in seen:
            continue
        seen.add(k)
        total += n
    return total


class SavedTensorMeter:
    """Bytes autograd saves for backward while it is active (one forward pass)."""

    def __init__(self, exclude: set):
        self.exclude = exclude  # storage keys of parameters
        self.seen: set = set()
        self.bytes = 0
        self._ctx: Any = None

    def _pack(self, t):
        if isinstance(t, torch.Tensor):
            k, n = _storage_key(t)
            if k not in self.exclude and k not in self.seen:
                self.seen.add(k)
                self.bytes += n
        return t

    @staticmethod
    def _unpack(t):
        return t

    def __enter__(self):
        self._ctx = torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack)
        self._ctx.__enter__()
        return self

    def __exit__(self, *exc):
        if self._ctx is not None:
            self._ctx.__exit__(*exc)
            self._ctx = None
        return False


def static_bytes(model: torch.nn.Module, optimizers) -> dict:
    seen: set = set()
    params = list(model.parameters())
    p = tensor_bytes(params, seen)
    g = tensor_bytes([x.grad for x in params if x.grad is not None], seen)
    states: list[torch.Tensor] = []
    for opt in optimizers:
        for st in opt.state.values():
            states.extend(v for v in st.values() if isinstance(v, torch.Tensor))
    o = tensor_bytes(states, seen)
    return {"params": p, "grads": g, "optimizer": o}


def param_storage_keys(model: torch.nn.Module) -> set:
    return {_storage_key(p)[0] for p in model.parameters()}


# ------------------------------------------------------------------ report

_UNITS = {
    "": 1,
    "B": 1,
    "K": 1024,
    "KB": 1024,
    "KIB": 1024,
    "M": 1024**2,
    "MB": 1024**2,
    "MIB": 1024**2,
    "G": 1024**3,
    "GB": 1024**3,
    "GIB": 1024**3,
    "T": 1024**4,
    "TB": 1024**4,
    "TIB": 1024**4,
}


def parse_bytes(s: str | int | float) -> int:
    if isinstance(s, (int, float)):
        return int(s)
    m = re.fullmatch(r"\s*([0-9.]+)\s*([a-zA-Z]*)\s*", s)
    if not m or m.group(2).upper() not in _UNITS:
        raise ValueError(f"can't read a size from {s!r} (e.g. 24GB, 512MiB)")
    return int(float(m.group(1)) * _UNITS[m.group(2).upper()])


def fmt_bytes(n: float | None) -> str:
    if n is None or not math.isfinite(n):
        return "n/a"
    for u in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or u == "TiB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024
    return str(n)


def report(run: str | Path | Run, batch_sizes=(), budget: str | int | None = None) -> dict:
    """Latest memory measurement of a run, and a forecast for other batch sizes."""
    r = run if isinstance(run, Run) else Run(run)
    vals = {}
    step = None
    for k in KEYS:
        sc = r.scalars.get(f"mem/{k}")
        if sc is not None and len(sc[0]):
            vals[k] = float(sc[1][-1])
            step = int(sc[0][-1]) if step is None else max(step, int(sc[0][-1]))
    if "params" not in vals:
        return {
            "measured": False,
            "message": "no memory measurement in this run (memory_every=0, or no optimizer step yet)",
        }
    static = vals.get("params", 0) + vals.get("grads", 0) + vals.get("optimizer", 0)
    batch = vals.get("batch")
    acts = vals.get("activations")
    out: dict[str, Any] = {"measured": True, "step": step, **{k: vals.get(k) for k in KEYS}, "static": static}
    per_sample = None
    basis = None
    if batch and acts is not None:
        per_sample, basis = acts / batch, "saved activations"
        if vals.get("peak"):
            per_sample, basis = max(vals["peak"] - static, 0.0) / batch, "measured CUDA peak"
    out.update(per_sample=per_sample, basis=basis)
    cap = parse_bytes(budget) if budget is not None else vals.get("device_total")
    out["budget"] = cap
    if per_sample and cap:
        out["max_batch"] = max(int((cap - static) // per_sample), 0)
    sizes = sorted({int(b) for b in batch_sizes} | ({int(batch)} if batch else set()))
    if per_sample is not None:
        out["forecast"] = [
            {"batch": b, "bytes": static + per_sample * b, "fits": None if not cap else static + per_sample * b <= cap}
            for b in sizes
        ]
    return out


def format_report(rep: dict) -> str:
    if not rep.get("measured"):
        return rep.get("message", "no memory measurement")
    lines = [f"memory at step {rep['step']}" + (f" (batch {int(rep['batch'])})" if rep.get("batch") else "")]
    for k in ("params", "grads", "optimizer", "activations", "peak", "device_total"):
        if rep.get(k) is not None:
            lines.append(f"  {k:<13} {fmt_bytes(rep[k]):>12}")
    if rep.get("per_sample") is not None:
        lines.append(f"  per sample    {fmt_bytes(rep['per_sample']):>12}  (from the {rep['basis']})")
    if rep.get("forecast"):
        lines.append("forecast (static + per sample x batch):")
        for f in rep["forecast"]:
            fit = "" if f["fits"] is None else ("  fits" if f["fits"] else "  DOES NOT FIT")
            lines.append(f"  batch {f['batch']:>6}: {fmt_bytes(f['bytes']):>12}{fit}")
    if rep.get("max_batch") is not None:
        lines.append(
            f"largest batch within {fmt_bytes(rep['budget'])}: ~{rep['max_batch']} (an estimate: keep a margin)"
        )
    return "\n".join(lines)
