"""Experimental: a structural certificate for an intervention, checked each time it is applied.

Registered as study C2-S (``experiments/track_c/C2S_REGISTRATION.md``). Not part of the stable API.

A certificate (``neuralsurgeon.structural-certificate/v1``) says what one application of an intervention did to a
pinned base: which tensors changed (digest before and after, largest absolute change, Frobenius norm, optional rank),
one digest over every other tensor, which forward hooks it attached, and how to go back. It is made by the checker
from what really happened (:func:`certify`), not declared by whoever wrote the intervention.

:func:`apply_checked` runs the intervention's own code on a model and refuses the result unless it matches the
certificate exactly; on refusal the model is put back and checked to be identical to before. :meth:`Applied.back`
goes back and checks the same.

What it guarantees is **structural**: which tensors and hooks change, by how much, and that going back is exact. It
says nothing about behaviour: a change of one row can change every answer. A hook's code is not certified, only where
it is attached. Changes outside tensors, hooks and the module tree (a global variable, a config field) are not seen.
The certificate is not signed; it is bound to the candidate digest by its content alone.

Version 2 (``neuralsurgeon.structural-certificate/v2``, registered as study L3 in
``experiments/looped/L3_REGISTRATION.md``) adds ``loops``: for a looped model (one that runs a shared stack a number
of times chosen at run time), the loop counts the certificate holds for and a probe digest at each. A model is looped
if a reader in :data:`LOOP_READERS` recognises it; readers are registered in code, never taken from a certificate.
A looped model is refused under a v1 certificate or ``loops: null``, at a loop count not certified, and when the
intervention changes its loop count. Going back is checked at every certified loop count. Whether an intervention
*works* at a loop count is not certified.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import platform
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from .registry import canonical

SCHEMA = "neuralsurgeon.structural-certificate/v1"
SCHEMA_V2 = "neuralsurgeon.structural-certificate/v2"
WAYS_BACK = ("restore", "detach")
HOOK_KINDS = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")


class StructuralRefused(RuntimeError):
    """The intervention did not match its certificate; the model was put back and checked."""


class StructuralDamage(StructuralRefused):
    """The model could not be put back exactly. Reload the base; do not use this model."""


# ---------------------------------------------------------------- loop readers


@dataclass(frozen=True)
class LoopReader:
    """Recognises a looped model and reads or sets the number of loops it runs."""

    name: str
    detect: Callable[[Any], bool]
    get: Callable[[Any], int]
    set: Callable[[Any, int], None]


LOOP_READERS: dict[str, LoopReader] = {}


def register_loop_reader(reader: LoopReader) -> None:
    if reader.name in LOOP_READERS:
        raise ValueError(f"loop reader {reader.name!r} already registered")
    LOOP_READERS[reader.name] = reader


def unregister_loop_reader(name: str) -> None:
    LOOP_READERS.pop(name, None)


def loop_reader_for(model: Any) -> LoopReader | None:
    """The reader that recognises ``model``, or None if no reader does (the model is not looped)."""
    found = [r for r in LOOP_READERS.values() if r.detect(model)]
    if len(found) > 1:
        raise StructuralRefused(f"more than one loop reader recognises the model: {sorted(r.name for r in found)}")
    return found[0] if found else None


def _ouro_detect(model: Any) -> bool:
    return type(model).__name__.startswith("Ouro") and hasattr(getattr(model, "model", None), "total_ut_steps")


def _ouro_get(model: Any) -> int:
    if getattr(model, "early_exit_step", None) is not None or getattr(model, "early_exit_threshold", None) is not None:
        raise StructuralRefused("early exit is on: the number of loops is not fixed")
    return int(model.model.total_ut_steps)


def _ouro_set(model: Any, loops: int) -> None:
    model.model.total_ut_steps = loops
    model.config.total_ut_steps = loops


register_loop_reader(LoopReader("ouro", _ouro_detect, _ouro_get, _ouro_set))


# ---------------------------------------------------------------- digests


def tensor_digest(name: str, t: Any) -> str:
    """SHA-256 over name, dtype, shape and bytes."""
    import torch

    h = hashlib.sha256(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
    if t.numel():
        a = t.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy()
        h.update(memoryview(a))
    return "sha256:" + h.hexdigest()


def tensors(model: Any) -> dict[str, Any]:
    """Every parameter and buffer by name (tied parameters once)."""
    out = dict(model.named_parameters())
    for n, b in model.named_buffers():
        out.setdefault("buffer:" + n, b)
    return out


def digests(model: Any) -> dict[str, str]:
    return {n: tensor_digest(n, t) for n, t in tensors(model).items()}


def combined(d: dict[str, str], names: Iterable[str]) -> str:
    return "sha256:" + hashlib.sha256(canonical([[n, d[n]] for n in sorted(names)])).hexdigest()


def modules_digest(model: Any) -> str:
    """The module tree: names, classes, and whether ``forward`` was replaced on an instance."""
    rows = [[n, f"{type(m).__module__}.{type(m).__qualname__}", "forward" in vars(m)] for n, m in model.named_modules()]
    return "sha256:" + hashlib.sha256(canonical(rows)).hexdigest()


def hook_census(model: Any) -> dict[tuple[str, str], list[int]]:
    """Ids of the hooks attached to each module, by kind."""
    out = {}
    for n, m in model.named_modules():
        for k in HOOK_KINDS:
            ids = list(getattr(m, k, {}) or {})
            if ids:
                out[(n, k)] = ids
    return out


def hook_rows(census: dict[tuple[str, str], list[int]]) -> list[dict[str, Any]]:
    return [{"module": n, "kind": k, "count": len(v)} for (n, k), v in sorted(census.items())]


def added_hooks(before: dict, after: dict) -> dict[tuple[str, str], list[int]]:
    out = {}
    for key, ids in after.items():
        new = [i for i in ids if i not in set(before.get(key, []))]
        if new:
            out[key] = new
    return out


def probe_digest(model: Any, probe: Any) -> str | None:
    if probe is None:
        return None
    import torch

    with torch.no_grad():
        out = model(probe)
    logits = getattr(out, "logits", out)
    return tensor_digest("probe", logits)


def _probe_all(model: Any, probe: Any, loops: Any) -> Any:
    """The probe digest, or for a looped model ``{loop count: digest}`` over ``loops = (reader, counts, current)``."""
    if loops is None:
        return probe_digest(model, probe)
    reader, counts, current = loops
    out = {}
    try:
        for t in counts:
            reader.set(model, t)
            out[str(t)] = probe_digest(model, probe)
    finally:
        reader.set(model, current)
    return out


def environment() -> dict[str, Any]:
    import torch

    return {
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "blas": _blas(),
    }


def _blas() -> str | None:
    try:
        import torch

        cfg = torch.__config__.show()
        for line in cfg.splitlines():
            if "BLAS_INFO" in line:
                return line.split("=", 1)[1].strip()
    except Exception:  # pragma: no cover - informational only
        return None
    return None


# ---------------------------------------------------------------- change measures


def change(before: Any, after: Any, rank: bool = False) -> dict[str, Any]:
    import torch

    d = after.detach().to("cpu", torch.float64) - before.detach().to("cpu", torch.float64)
    out: dict[str, Any] = {
        "max_abs": float(d.abs().max()) if d.numel() else 0.0,
        "frobenius": float(d.norm()) if d.numel() else 0.0,
    }
    out["finite"] = math.isfinite(out["max_abs"]) and math.isfinite(out["frobenius"])
    if rank and d.dim() == 2 and out["finite"]:  # numerical rank at the tensor's own precision
        eps = torch.finfo(after.dtype).eps if after.dtype.is_floating_point else 0.0
        out["rank"] = int(torch.linalg.matrix_rank(d, rtol=max(d.shape) * eps))
    return out


# ---------------------------------------------------------------- certificate

Apply = Callable[[Any], Any]  # mutates the model; may return a detach callable (hook interventions)


def certify(
    model: Any,
    apply: Apply,
    *,
    candidate_digest: str,
    operation: str,
    base: dict[str, str],
    probe: Any = None,
    declare_rank: bool = False,
    loops: list[int] | None = None,
    version: int = 1,
) -> dict[str, Any]:
    """Apply once, record what happened, go back, and check the model is as before. Returns the certificate.

    For a looped model, ``loops`` lists the loop counts to certify (the current one among them) and ``probe`` is
    required; the certificate is then version 2. ``version=2`` without ``loops`` gives ``loops: null``.
    """
    reader = loop_reader_for(model)
    lp = None
    if reader is None and loops is not None:
        raise StructuralRefused("loop counts given, but no loop reader recognises the model")
    if reader is not None:
        if loops is None:
            raise StructuralRefused(f"a looped model ({reader.name}) needs the loop counts to certify")
        counts = sorted(set(loops))
        if not counts or counts != list(loops) or any(not _positive_int(t) for t in counts):
            raise StructuralRefused("loop counts must be sorted, distinct, positive integers")
        if probe is None:
            raise StructuralRefused("a looped model needs a probe input")
        current = reader.get(model)
        if current not in counts:
            raise StructuralRefused(f"the model runs {current} loops, which is not among {counts}")
        lp = (reader, counts, current)
    if version not in (1, 2):
        raise StructuralRefused("unknown certificate version")
    v2 = lp is not None or version == 2
    before = digests(model)
    names = set(before)
    mods = modules_digest(model)
    hooks0 = hook_census(model)
    probe0 = _probe_all(model, probe, lp)
    keep = {n: t.detach().clone() for n, t in tensors(model).items()}
    detach = None
    try:
        detach = apply(model)
        if lp is not None and reader.get(model) != lp[2]:
            raise StructuralRefused("the intervention changed the number of loops; it cannot be certified")
        now = tensors(model)
        if set(now) != names:
            raise StructuralRefused("the intervention added or removed tensors; it cannot be certified")
        if modules_digest(model) != mods:
            raise StructuralRefused("the intervention changed the module tree; it cannot be certified")
        after = digests(model)
        changed = sorted(n for n in names if after[n] != before[n])
        rows = []
        for n in changed:
            if tuple(now[n].shape) != tuple(keep[n].shape) or now[n].dtype != keep[n].dtype:
                raise StructuralRefused(f"{n} changed shape or dtype; it cannot be certified")
            m = change(keep[n], now[n], rank=declare_rank)
            if not m["finite"]:
                raise StructuralRefused(f"the change of {n} is not finite; it cannot be certified")
            row = {
                "name": n,
                "shape": list(now[n].shape),
                "dtype": str(now[n].dtype),
                "before": before[n],
                "after": after[n],
                "max_abs": m["max_abs"],
                "frobenius": m["frobenius"],
            }
            if "rank" in m:
                row["rank"] = m["rank"]
            rows.append(row)
        added = added_hooks(hooks0, hook_census(model))
        if rows and added:
            raise StructuralRefused("an intervention either changes tensors or attaches hooks, not both")
        if not rows and not added:
            raise StructuralRefused("the intervention changed nothing")
        cert = {
            "schema": SCHEMA_V2 if v2 else SCHEMA,
            "base": dict(base),
            "candidate_digest": candidate_digest,
            "operation": operation,
            "changed": rows,
            "untouched_digest": combined(before, names - set(changed)),
            "modules_digest": mods,
            "hooks_base": hook_rows(hooks0),
            "hooks": hook_rows(added),
            "way_back": "detach" if added else "restore",
            "probe_digest": probe0[str(lp[2])] if lp is not None else probe0,
            "environment": environment(),
        }
        if v2:
            cert["loops"] = (
                None if lp is None else {"read_by": reader.name, "certified": lp[1], "probe_digests": dict(probe0)}
            )
    except BaseException:
        _put_back(model, keep, detach, hooks0, lp)
        _check_same(model, before, mods, hooks0, probe, probe0, "after refusing to certify", lp)
        raise
    _put_back(model, keep, detach, hooks0, lp)
    _check_same(model, before, mods, hooks0, probe, probe0, "after certifying", lp)
    problems = check_shape(cert)
    if problems:  # pragma: no cover - our own output
        raise StructuralRefused("; ".join(problems))
    return cert


def check_shape(cert: Any) -> list[str]:
    """Problems with a certificate's form (not with a model)."""
    p: list[str] = []
    if not isinstance(cert, dict):
        return ["certificate is not an object"]
    want = {
        "schema",
        "base",
        "candidate_digest",
        "operation",
        "changed",
        "untouched_digest",
        "modules_digest",
        "hooks_base",
        "hooks",
        "way_back",
        "probe_digest",
        "environment",
    }
    if cert.get("schema") == SCHEMA_V2:
        want = want | {"loops"}
    if set(cert) != want:
        p.append(f"fields {sorted(set(cert) ^ want)} missing or unknown")
        return p
    if cert["schema"] not in (SCHEMA, SCHEMA_V2):
        p.append("unknown schema")
    if cert["schema"] == SCHEMA_V2:
        p += _check_loops(cert["loops"])
    if cert["way_back"] not in WAYS_BACK:
        p.append("unknown way back")
    if not isinstance(cert["changed"], list) or not isinstance(cert["hooks"], list):
        p.append("changed and hooks must be lists")
        return p
    if cert["way_back"] == "restore" and (not cert["changed"] or cert["hooks"]):
        p.append("restore needs changed tensors and no hooks")
    if cert["way_back"] == "detach" and (cert["changed"] or not cert["hooks"]):
        p.append("detach needs hooks and no changed tensors")
    seen = set()
    for r in cert["changed"]:
        if not isinstance(r, dict) or set(r) - {"rank"} != {
            "name",
            "shape",
            "dtype",
            "before",
            "after",
            "max_abs",
            "frobenius",
        }:
            p.append("a changed row has the wrong fields")
            continue
        if r["name"] in seen:
            p.append(f"{r['name']} listed twice")
        seen.add(r["name"])
        for k in ("max_abs", "frobenius"):
            if not isinstance(r[k], int | float) or isinstance(r[k], bool) or not math.isfinite(r[k]) or r[k] < 0:
                p.append(f"{r['name']}: {k} is not a finite number ≥ 0")
    try:
        canonical(cert)
    except (TypeError, ValueError) as e:
        p.append(f"not strict JSON: {e}")
    return p


def _positive_int(t: Any) -> bool:
    return isinstance(t, int) and not isinstance(t, bool) and t >= 1


def _check_loops(lp: Any) -> list[str]:
    if lp is None:
        return []
    if not isinstance(lp, dict) or set(lp) != {"read_by", "certified", "probe_digests"}:
        return ["loops has the wrong fields"]
    p = []
    c = lp["certified"]
    if not isinstance(lp["read_by"], str) or not lp["read_by"]:
        p.append("loops.read_by must name a loop reader")
    if not isinstance(c, list) or not c or not all(_positive_int(t) for t in c) or c != sorted(set(c)):
        p.append("loops.certified must be sorted, distinct, positive integers")
        return p
    d = lp["probe_digests"]
    if not isinstance(d, dict) or set(d) != {str(t) for t in c}:
        p.append("loops.probe_digests must hold one digest for every certified loop count")
    elif not all(isinstance(v, str) and v.startswith("sha256:") for v in d.values()):
        p.append("loops.probe_digests must be sha256 digests")
    return p


# ---------------------------------------------------------------- checked application


@dataclass
class Applied:
    """An intervention applied under its certificate. Call :meth:`back` to go back exactly."""

    model: Any
    certificate: dict[str, Any]
    seconds: dict[str, float]
    _keep: dict[str, Any] = field(repr=False)
    _detach: Any = field(repr=False)
    _before: dict[str, str] = field(repr=False)
    _mods: str = field(repr=False)
    _hooks0: dict = field(repr=False)
    _probe: Any = field(repr=False)
    _probe0: Any = field(repr=False)
    _done: bool = field(default=False, repr=False)
    _loops: Any = field(default=None, repr=False)

    def back(self) -> None:
        if self._done:
            raise StructuralRefused("already gone back")
        self._done = True
        problems = []
        if self._detach is not None:
            self._detach()
            self._detach = None
        left = added_hooks(self._hooks0, hook_census(self.model))
        if left:
            problems.append(f"hooks still attached after the way back: {hook_rows(left)}")
        _put_back(self.model, self._keep, None, self._hooks0, self._loops)
        try:
            _check_same(
                self.model,
                self._before,
                self._mods,
                self._hooks0,
                self._probe,
                self._probe0,
                "after going back",
                self._loops,
            )
        except StructuralDamage as e:
            problems.append(str(e))
            raise StructuralDamage("; ".join(problems)) from None
        if problems:
            raise StructuralRefused("; ".join(problems) + " (removed by the checker; the model is as before)")


def apply_checked(
    model: Any, cert: dict[str, Any], apply: Apply, *, probe: Any = None, clock: Callable[[], float] | None = None
) -> Applied:
    """Run ``apply`` on ``model`` and refuse unless the result matches ``cert`` exactly."""
    import time

    clock = clock or time.perf_counter
    t0 = clock()
    problems = check_shape(cert)
    if problems:
        raise StructuralRefused("bad certificate: " + "; ".join(problems))
    lp = _loops_for(model, cert, probe)
    before = digests(model)
    names = set(before)
    listed = {r["name"]: r for r in cert["changed"]}
    mods = modules_digest(model)
    hooks0 = hook_census(model)
    # 1. the base is the one certified
    bad = [n for n, r in listed.items() if before.get(n) != r["before"]]
    if bad:
        raise StructuralRefused(f"not the certified base: {bad[:3]} differ before applying")
    if combined(before, names - set(listed)) != cert["untouched_digest"]:
        raise StructuralRefused("not the certified base: the other tensors differ before applying")
    if mods != cert["modules_digest"]:
        raise StructuralRefused("not the certified base: the module tree differs")
    if hook_rows(hooks0) != cert["hooks_base"]:
        raise StructuralRefused("not the certified base: other hooks are attached")
    probe0 = _probe_all(model, probe, lp)
    if lp is not None:
        bad_t = [t for t, d in probe0.items() if cert["loops"]["probe_digests"][t] != d]
        if bad_t:
            raise StructuralRefused(f"not the certified base: the probe differs at loop counts {bad_t}")
    # 2. keep a copy of every tensor (so that a write outside the certificate can be undone too)
    keep = {n: t.detach().clone() for n, t in tensors(model).items()}
    t1 = clock()
    detach = None
    try:
        detach = apply(model)
        t2 = clock()
        why = None
        if lp is not None and _loops_now(model, lp) != lp[2]:
            why = "the intervention changed the number of loops"
        why = why or _mismatch(model, cert, listed, names, keep, mods, hooks0)
    except Exception as e:  # the intervention's own code failed
        t2 = clock()
        why = f"the intervention raised {type(e).__name__}: {e}"
    if why:
        _put_back(model, keep, detach, hooks0, lp)
        _check_same(model, before, mods, hooks0, probe, probe0, "after refusing", lp)
        raise StructuralRefused(why + " (the model was put back and is as before)")
    t3 = clock()
    return Applied(
        model,
        cert,
        {"checks_before": t1 - t0, "apply": t2 - t1, "checks_after": t3 - t2},
        keep,
        detach,
        before,
        mods,
        hooks0,
        probe,
        probe0,
        _loops=lp,
    )


def _loops_now(model: Any, lp: Any) -> Any:
    try:
        return lp[0].get(model)
    except StructuralRefused as e:
        return str(e)


def _loops_for(model: Any, cert: dict[str, Any], probe: Any) -> Any:
    """``(reader, certified counts, current count)`` for a looped model, None otherwise; refuses a mismatch."""
    reader = loop_reader_for(model)
    lp = cert.get("loops") if cert["schema"] == SCHEMA_V2 else None
    if reader is None:
        if lp is not None:
            raise StructuralRefused("the certificate is for a looped model; no loop reader recognises this one")
        return None
    if lp is None:
        raise StructuralRefused(
            f"a looped model ({reader.name}) needs a version 2 certificate with its loop counts; refused"
        )
    if lp["read_by"] not in LOOP_READERS:
        raise StructuralRefused(f"unknown loop reader {lp['read_by']!r}")
    if lp["read_by"] != reader.name:
        raise StructuralRefused(f"the certificate's loop reader is {lp['read_by']!r}, the model's is {reader.name!r}")
    if probe is None:
        raise StructuralRefused("a looped model needs the probe input to check every certified loop count")
    current = reader.get(model)
    if current not in lp["certified"]:
        raise StructuralRefused(f"the model runs {current} loops; certified only for {lp['certified']}")
    return (reader, list(lp["certified"]), current)


def _mismatch(model, cert, listed, names, keep, mods, hooks0) -> str | None:
    now = tensors(model)
    if set(now) != names:
        return "tensors were added or removed"
    if modules_digest(model) != mods:
        return "the module tree changed"
    after = digests(model)
    for n, r in listed.items():
        t = now[n]
        if list(t.shape) != r["shape"] or str(t.dtype) != r["dtype"]:
            return f"{n} changed shape or dtype"
        if after[n] != r["after"]:
            m = change(keep[n], t)
            return f"{n} is not as certified (largest change {m['max_abs']!r}, certified {r['max_abs']!r})"
        m = change(keep[n], t, rank="rank" in r)
        if not m["finite"] or m["max_abs"] > r["max_abs"] or m["frobenius"] > r["frobenius"]:
            return f"{n}: change beyond its bound"
        if "rank" in r and m.get("rank", math.inf) > r["rank"]:
            return f"{n}: rank above the certified rank"
    others = names - set(listed)
    if combined(after, others) != cert["untouched_digest"]:
        moved = sorted(n for n in others if after[n] != tensor_digest(n, keep[n]))
        return f"tensors outside the certificate changed: {moved[:3]}"
    if hook_rows(added_hooks(hooks0, hook_census(model))) != cert["hooks"]:
        return "the hooks attached are not the certified ones"
    return None


def _put_back(model, keep, detach, hooks0, loops=None) -> None:
    import torch

    if loops is not None:
        loops[0].set(model, loops[2])
    if detach is not None:
        with contextlib.suppress(Exception):  # leftovers are removed below and the result is checked
            detach()
    for (n, k), ids in added_hooks(hooks0, hook_census(model)).items():
        mod = model.get_submodule(n) if n else model
        for i in ids:
            for extra in (k, k + "_with_kwargs", "_forward_hooks_always_called"):
                getattr(mod, extra, {}).pop(i, None)
    now = tensors(model)
    with torch.no_grad():
        for n, t in keep.items():
            cur = now.get(n)
            if cur is None:
                continue
            if cur.shape != t.shape or cur.dtype != t.dtype:
                cur.data = t.clone()
            else:
                cur.copy_(t)


def _check_same(model, before, mods, hooks0, probe, probe0, when: str, loops=None) -> None:
    now = digests(model)
    if now != before:
        diff = sorted(n for n in set(now) | set(before) if now.get(n) != before.get(n))
        raise StructuralDamage(f"model not as before {when}: {diff[:3]} differ")
    if modules_digest(model) != mods:
        raise StructuralDamage(f"module tree not as before {when}")
    if hook_census(model) != hooks0:
        raise StructuralDamage(f"hooks not as before {when}")
    if loops is not None and _loops_now(model, loops) != loops[2]:
        raise StructuralDamage(f"number of loops not as before {when}")
    if probe is not None and _probe_all(model, probe, loops) != probe0:
        raise StructuralDamage(f"probe output not as before {when}")
