"""Checkpoint diff: what changed inside a model between two checkpoints.

    report = ns.diff("ckpt_10k.pt", "ckpt_20k.pt")                     # weights only
    report = ns.diff(a, b, model=MyNet(), probe=val_loader)             # + representations, behaviour
    print(report.summary())

Checkpoints can be ``nn.Module``s, state dicts, files saved with
``torch.save`` (a state dict, or a dict with a "model"/"state_dict" key), or
snapshots of a recorded run written as ``"runs/my-run@12000"``.

Levels:
- **weights**: per parameter, relative change, cosine similarity, norm ratio;
  for matrices, effective rank before/after and the effective rank of the
  update itself (fine-tuning updates are often very low-rank).
- **representations** (needs ``model`` and ``probe``): linear CKA between the
  two checkpoints' activations for every leaf module.
- **units**: ReLU-family units that died or came back.
- **behaviour**: prediction agreement and, when the probe yields labels,
  accuracy of each checkpoint and the examples that flipped.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from . import _stats as S

MAX_SVD_DIM = 2048


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------


def load_state(x: Any, trust: bool = False) -> dict[str, torch.Tensor]:
    if isinstance(x, nn.Module):
        return {k: v.detach().cpu() for k, v in x.state_dict().items()}
    if isinstance(x, (str, Path)):
        s = str(x)
        from .store import Run, safe_load

        if "@" in s and not Path(s).exists():
            path, step = s.rsplit("@", 1)
            x = Run(path).snapshot_path(int(step))
        f = Path(x)
        x = safe_load(f, trust=trust)
        if isinstance(x, dict) and x.get("frozen_base"):  # a snapshot that refers to its run's frozen base
            x = Run(f.parent.parent).snapshot_model_state(snap=x, trust=trust)
    if isinstance(x, dict):
        for key in ("model", "state_dict", "model_state_dict"):
            if key in x and isinstance(x[key], dict):
                x = x[key]
                break
        return {k: v.detach().cpu() for k, v in x.items() if isinstance(v, torch.Tensor)}
    raise TypeError(f"can't load a checkpoint from {type(x).__name__}")


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


@dataclass
class ParamDiff:
    name: str
    shape: list[int]
    rel_change: float
    cosine: float
    norm_ratio: float
    eff_rank_a: float | None = None
    eff_rank_b: float | None = None
    update_eff_rank: float | None = None
    max_rank: int | None = None


@dataclass
class LayerDiff:
    name: str
    module_type: str
    cka: float | None = None
    died: int | None = None
    revived: int | None = None
    units: int | None = None


@dataclass
class DiffReport:
    a: str
    b: str
    params: list[ParamDiff] = field(default_factory=list)
    layers: list[LayerDiff] = field(default_factory=list)
    behaviour: dict[str, Any] = field(default_factory=dict)
    missing_in_b: list[str] = field(default_factory=list)
    missing_in_a: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """JSON-ready dict (non-finite numbers become None)."""
        return _clean(asdict(self))

    def save(self, path: str | Path) -> Path:
        """Write the report as JSON to `path` and return it."""
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=1))
        return path

    def most_changed(self, n: int = 10) -> list[ParamDiff]:
        """The `n` parameters with the largest relative change."""
        return sorted(self.params, key=lambda p: -(p.rel_change if math.isfinite(p.rel_change) else 1e30))[:n]

    def summary(self, top: int = 10) -> str:
        """Human-readable text report listing the `top` most-changed parameters."""
        lines = [f"diff {self.a}  ->  {self.b}"]
        if self.missing_in_a or self.missing_in_b:
            lines.append(f"  parameters only in A: {len(self.missing_in_b)}, only in B: {len(self.missing_in_a)}")
        if self.params:
            lines.append(f"\n  Most changed parameters (of {len(self.params)}):")
            lines.append(f"    {'parameter':<36} {'rel.change':>10} {'cosine':>8} {'norm B/A':>9} {'update rank':>12}")
            for p in self.most_changed(top):
                ur = f"{p.update_eff_rank:.1f}/{p.max_rank}" if p.update_eff_rank is not None else "—"
                lines.append(f"    {p.name:<36} {p.rel_change:>10.3g} {p.cosine:>8.4f} {p.norm_ratio:>9.3f} {ur:>12}")
            low = [
                p
                for p in self.params
                if p.update_eff_rank is not None
                and p.max_rank
                and p.max_rank >= 16
                and p.update_eff_rank < 0.1 * p.max_rank
                and p.rel_change > 1e-4
            ]
            if low:
                lines.append(
                    f"\n  Low-rank updates (effective rank < 10% of max): {', '.join(p.name for p in low[:8])}"
                    + (" …" if len(low) > 8 else "")
                )
        if any(l.cka is not None for l in self.layers):
            lines.append("\n  Representation similarity (linear CKA, 1 = same up to rotation/scale):")
            for l in sorted((l for l in self.layers if l.cka is not None), key=lambda l: l.cka or 0.0)[:top]:
                bar = "█" * round((l.cka or 0) * 20)
                lines.append(f"    {l.name + ' (' + l.module_type + ')':<36} {l.cka:6.3f} {bar}")
        changed_units = [l for l in self.layers if (l.died or 0) + (l.revived or 0) > 0]
        if changed_units:
            lines.append("\n  Units that died / came back:")
            for l in changed_units[:top]:
                lines.append(
                    f"    {l.name + ' (' + l.module_type + ')':<36} died {l.died}, revived {l.revived} of {l.units}"
                )
        b = self.behaviour
        if b:
            lines.append("\n  Behaviour on the probe set:")
            lines.append(
                f"    examples: {b.get('examples')}, prediction agreement: {b.get('agreement', float('nan')):.1%}"
            )
            if "accuracy_a" in b:
                lines.append(
                    f"    accuracy A {b['accuracy_a']:.1%} -> B {b['accuracy_b']:.1%}  "
                    f"(fixed {b['fixed']}, broke {b['broke']})"
                )
        return "\n".join(lines)


def _clean(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


# --------------------------------------------------------------------------
# weights
# --------------------------------------------------------------------------


def _eff_rank(m: torch.Tensor) -> tuple[float, int] | None:
    """Effective rank (exp of the entropy of normalized singular values)."""
    if m.ndim < 2:
        return None
    m = m.reshape(m.shape[0], -1).double()
    if max(m.shape) > MAX_SVD_DIM or min(m.shape) < 2:
        return None
    sv = torch.linalg.svdvals(m)
    tot = sv.sum()
    if tot <= 0 or not torch.isfinite(tot):
        return 0.0, min(m.shape)
    p = sv / tot
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum())), min(m.shape)


def diff_weights(sa: dict, sb: dict, spectral: bool = True) -> tuple[list[ParamDiff], list[str], list[str]]:
    out = []
    for name, a in sa.items():
        b = sb.get(name)
        if b is None or b.shape != a.shape or not a.is_floating_point():
            continue
        a64, b64 = a.double().reshape(-1), b.double().reshape(-1)
        na, nb = a64.norm().item(), b64.norm().item()
        d = (b64 - a64).norm().item()
        rel = d / na if na > 0 else (0.0 if d == 0 else float("inf"))
        cos = float(torch.dot(a64, b64) / (na * nb)) if na > 0 and nb > 0 else float("nan")
        pd = ParamDiff(name, list(a.shape), rel, cos, nb / na if na > 0 else float("nan"))
        if spectral and a.ndim >= 2:
            ra, rb, ru = _eff_rank(a), _eff_rank(b), _eff_rank(b - a)
            if ra is not None:
                pd.eff_rank_a, pd.max_rank = ra
                pd.eff_rank_b = rb[0] if rb else None
                pd.update_eff_rank = ru[0] if ru and d > 0 else None
        out.append(pd)
    missing_b = [k for k in sa if k not in sb]
    missing_a = [k for k in sb if k not in sa]
    return out, missing_b, missing_a


# --------------------------------------------------------------------------
# representations and behaviour
# --------------------------------------------------------------------------


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Linear CKA between [n, p] and [n, q] activations (Kornblith et al. 2019)."""
    x = x.double() - x.double().mean(0, keepdim=True)
    y = y.double() - y.double().mean(0, keepdim=True)
    if x.shape[1] > x.shape[0] or y.shape[1] > y.shape[0]:
        kx, ky = x @ x.T, y @ y.T  # Gram form when features outnumber examples
        hsic = (kx * ky).sum()
        den = kx.norm() * ky.norm()
    else:
        hsic = (y.T @ x).norm() ** 2
        den = (x.T @ x).norm() * (y.T @ y).norm()
    if den <= 0:
        return float("nan")
    return float(hsic / den)


def _split_batch(batch):
    """-> (model args, labels or None)"""
    if (
        isinstance(batch, (list, tuple))
        and len(batch) >= 2
        and isinstance(batch[1], torch.Tensor)
        and not batch[1].is_floating_point()
    ):
        return (batch[0],), {}, batch[1]
    if isinstance(batch, dict):
        kw = dict(batch)
        labels = kw.pop("labels", None)
        return (), kw, labels
    if isinstance(batch, (list, tuple)):
        return tuple(batch), {}, None
    return (batch,), {}, None


def _first_tensor(out):
    if isinstance(out, torch.Tensor):
        return out
    for key in ("logits",):
        v = getattr(out, key, None)
        if v is None and isinstance(out, dict):
            v = out.get(key)
        if isinstance(v, torch.Tensor):
            return v
    if isinstance(out, (list, tuple)):
        for o in out:
            if isinstance(o, torch.Tensor):
                return o
    if isinstance(out, dict):
        for o in out.values():
            if isinstance(o, torch.Tensor):
                return o
    return None


@torch.no_grad()
def _collect(
    model: nn.Module, probe: Iterable, max_examples: int, device
) -> tuple[dict, dict, torch.Tensor | None, torch.Tensor | None]:
    acts: dict[str, list[torch.Tensor]] = {}
    alive: dict[str, torch.Tensor] = {}
    types: dict[str, str] = {}
    handles = []
    layout: dict[str, str | None] = {"last": None}  # see _stats.channel_dim_for
    for name, mod in model.named_modules():
        if len(list(mod.children())) or mod is model:
            continue
        types[name] = type(mod).__name__

        def hook(m, i, o, name=name):
            t = _first_tensor(o)
            if t is None or not t.is_floating_point():
                return
            acts.setdefault(name, []).append(t.detach().float().reshape(t.shape[0], -1).cpu())
            prev, layout["last"] = layout["last"], S.layout_of(m) or layout["last"]
            if S.dead_kind(m) and t.ndim >= 2:
                c = S.channel_dim_for(m, t, prev) % t.ndim
                a = (t.movedim(c, -1).reshape(-1, t.shape[c]) > 0).any(0).cpu()
                alive[name] = a if name not in alive else (alive[name] | a)

        handles.append(mod.register_forward_hook(hook))
    outs, labels = [], []
    n = 0
    was_training = model.training
    model.eval()
    try:
        for batch in probe:
            args, kw, y = _split_batch(batch)
            args = tuple(a.to(device) if isinstance(a, torch.Tensor) else a for a in args)
            kw = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in kw.items()}
            out = _first_tensor(model(*args, **kw))
            if out is not None:
                outs.append(out.detach().float().cpu())
            if y is not None:
                labels.append(y.cpu())
            n += len(outs[-1]) if outs else 0
            if n >= max_examples:
                break
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    cat = {k: torch.cat(v)[:max_examples] for k, v in acts.items()}
    out = torch.cat(outs)[:max_examples] if outs else None
    lab = torch.cat(labels)[:max_examples] if labels else None
    return {"acts": cat, "types": types}, alive, out, lab


def diff(
    a: Any,
    b: Any,
    *,
    model: nn.Module | None = None,
    probe: Iterable | None = None,
    max_examples: int = 1024,
    spectral: bool = True,
    device: str | torch.device = "cpu",
    trust: bool = False,
) -> DiffReport:
    """Compare two checkpoints. See the module docstring.

    Files load with ``torch.load(weights_only=True)``; pass ``trust=True`` only
    for checkpoints from a trusted source that need full unpickling."""
    sa, sb = load_state(a, trust), load_state(b, trust)
    rep = DiffReport(_name(a), _name(b))
    rep.params, rep.missing_in_b, rep.missing_in_a = diff_weights(sa, sb, spectral=spectral)

    if model is not None and probe is not None:
        probe = list(probe) if not isinstance(probe, list) else probe
        ma, mb = copy.deepcopy(model).to(device), copy.deepcopy(model).to(device)
        ma.load_state_dict(sa)
        mb.load_state_dict(sb)
        ca, alive_a, out_a, lab = _collect(ma, probe, max_examples, device)
        cb, alive_b, out_b, _ = _collect(mb, probe, max_examples, device)
        for name, xa in ca["acts"].items():
            xb = cb["acts"].get(name)
            ld = LayerDiff(name, ca["types"].get(name, "?"))
            if xb is not None and xa.shape == xb.shape and len(xa) > 2:
                ld.cka = linear_cka(xa, xb)
            if name in alive_a and name in alive_b:
                ld.units = int(alive_a[name].numel())
                ld.died = int((alive_a[name] & ~alive_b[name]).sum())
                ld.revived = int((~alive_a[name] & alive_b[name]).sum())
            rep.layers.append(ld)
        if out_a is not None and out_b is not None and out_a.shape == out_b.shape:
            beh: dict[str, Any] = {"examples": int(out_a.shape[0])}
            if out_a.ndim == 2 and out_a.shape[1] > 1:
                pa, pb = out_a.argmax(1), out_b.argmax(1)
                beh["agreement"] = float((pa == pb).float().mean())
                if lab is not None and lab.shape[0] == pa.shape[0]:
                    ra, rb = pa == lab, pb == lab
                    beh.update(
                        accuracy_a=float(ra.float().mean()),
                        accuracy_b=float(rb.float().mean()),
                        fixed=int((~ra & rb).sum()),
                        broke=int((ra & ~rb).sum()),
                        broke_examples=torch.nonzero(ra & ~rb).flatten()[:50].tolist(),
                        fixed_examples=torch.nonzero(~ra & rb).flatten()[:50].tolist(),
                    )
            else:
                beh["output_rel_change"] = float((out_b - out_a).norm() / out_a.norm().clamp_min(1e-12))
            rep.behaviour = beh
    return rep


def _name(x) -> str:
    if isinstance(x, (str, Path)):
        return str(x)
    if isinstance(x, nn.Module):
        return f"<{type(x).__name__}>"
    return f"<{type(x).__name__}>"
