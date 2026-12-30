"""The flight recorder: hooks that capture per-step statistics of a training run."""

from __future__ import annotations

import collections
import contextlib
import copy
import functools
import os
import re
import sys
import threading
import time
import types
import weakref
from collections.abc import Iterable, Iterator
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn

from . import _stats as S
from .store import (
    FORMAT_VERSION,
    FROZEN_BASE,
    RunWriter,
    atomic_save,
    capture_rng_state,
    claim_dir,
    safe_load,
    tensor_digest,
)

if TYPE_CHECKING:
    from .surgery import Surgeon

# Open sessions. Each thread has its own stack of the sessions it started, so
# loss capture and ns.log() go to the right session when sessions are nested
# or run in different threads; one shared patch of Tensor.backward serves all.
_OPEN: list[Session] = []
_LOCAL = threading.local()
_PATCH_LOCK = threading.Lock()
_ORIG_BACKWARD: Any = None
_PATCH_USERS = 0  # open sessions holding the backward patch


def _thread_stack() -> list:
    st = getattr(_LOCAL, "stack", None)
    if st is None:
        st = _LOCAL.stack = []
    return st


class NonFiniteError(RuntimeError):
    """Raised when halt_on_nonfinite=True and a NaN/Inf appears."""


def current() -> Session | None:
    """The innermost open session (this thread's first, then any), or None."""
    st = _thread_stack()
    if st:
        return st[-1]
    return _OPEN[-1] if _OPEN else None


def _first_tensor(out: Any) -> torch.Tensor | None:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)):
        for o in out:
            if isinstance(o, torch.Tensor):
                return o
    if isinstance(out, dict):
        # Hugging Face ModelOutput: the logits are the model's output; "loss" comes first
        if isinstance(out.get("logits"), torch.Tensor):
            return out["logits"]
        for o in out.values():
            if isinstance(o, torch.Tensor):
                return o
    return None


def _loss_of(out: Any) -> torch.Tensor | None:
    if isinstance(out, torch.Tensor) and out.numel() == 1 and out.is_floating_point():
        return out
    loss = getattr(out, "loss", None)
    if loss is None and isinstance(out, dict):
        loss = out.get("loss")
    if isinstance(loss, torch.Tensor) and loss.numel() == 1:
        return loss
    return None


def _unwrap_compiled(model: nn.Module) -> tuple[nn.Module, bool]:
    """The module behind ``torch.compile(model)``, and whether compilation is involved.

    Names, snapshots and surgery use the inner module, so a compiled run uses the
    same parameter names as an eager one (``0.weight``, not ``_orig_mod.0.weight``)."""
    inner = model
    while isinstance(getattr(inner, "_orig_mod", None), nn.Module):
        inner = inner._orig_mod  # type: ignore[assignment]
    compiled = inner is not model or any(getattr(m, "_compiled_call_impl", None) is not None for m in inner.modules())
    return inner, compiled


def _hook_dispatch_code() -> Any:
    make = getattr(torch.optim.Optimizer, "profile_hook_step", None)
    return make(lambda *a, **k: None).__code__ if make is not None else None


_HOOK_DISPATCH = _hook_dispatch_code()


def _optimizer_classes() -> list[type[torch.optim.Optimizer]]:
    out: list[type[torch.optim.Optimizer]] = []
    todo: list[type[torch.optim.Optimizer]] = [torch.optim.Optimizer]
    while todo:
        cls = todo.pop()
        out.append(cls)
        todo.extend(cls.__subclasses__())
    return out


_LOSS_NODES = {
    "NllLossBackward0": "classification",  # cross_entropy, nll_loss
    "NllLoss2DBackward0": "classification",
    "BinaryCrossEntropyBackward0": "binary",
    "BinaryCrossEntropyWithLogitsBackward0": "binary",
    "MseLossBackward0": "regression",
    "L1LossBackward0": "regression",
    "SmoothL1LossBackward0": "regression",
    "HuberLossBackward0": "regression",
}


def _loss_kind(loss: torch.Tensor, max_nodes: int = 32) -> str | None:
    """What kind of loss produced `loss`, read from its autograd graph.

    Looks through a few nodes (a loss is often scaled, negated or summed before
    backward) for a known loss function; None if there is none."""
    todo = [loss.grad_fn]
    seen = 0
    while todo and seen < max_nodes:
        fn = todo.pop(0)
        if fn is None:
            continue
        seen += 1
        kind = _LOSS_NODES.get(type(fn).__name__)
        if kind is not None:
            return kind
        todo.extend(f for f, _ in fn.next_functions)
    return None


def _restore_step_hooks(optimizers: Iterable[torch.optim.Optimizer] = ()) -> None:
    """Put back optimizer step-hook dispatch where torch.compile removed it.

    torch 2.1's Dynamo, the first time it compiles anything, unwraps every
    optimizer class's ``step``, which silently disables all step hooks: the
    recorder's, LR schedulers' bookkeeping aside, and the user's own. This wraps
    them again exactly as ``Optimizer.__init__`` does (newer torch keeps them).

    With ``optimizers``, only their classes are checked (cheap enough for every
    step); otherwise every optimizer class is."""
    if _HOOK_DISPATCH is None:
        return
    opts = list(optimizers)
    classes: Iterable[Any] = {c for o in opts for c in type(o).__mro__} if opts else _optimizer_classes()
    for cls in classes:
        step = cls.__dict__.get("step")
        if step is None or not getattr(step, "hooked", False):
            continue  # not yet wrapped by torch: its first instance will do it
        if getattr(step, "__code__", None) is not _HOOK_DISPATCH:
            wrapped = torch.optim.Optimizer.profile_hook_step(step)
            wrapped.hooked = True  # type: ignore[attr-defined]
            cls.step = wrapped


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", s).strip("-") or "run"


# Capture profiles. Explicit arguments override them.
PROFILES: dict[str, dict[str, Any]] = {
    # monitoring for long runs: statistics every 10th step, no activation gradients
    "light": dict(
        stats_every=10,
        capture=("act", "grad", "weight", "update", "opt"),
        hist_every=500,
        weight_every=10,
        update_every=10,
        exact_nonfinite=False,
        memory_every=1000,
    ),
    # debugging (the default): everything, every step; weights/updates every 10th
    "standard": dict(
        stats_every=1,
        capture=("act", "act_grad", "grad", "weight", "update", "opt"),
        hist_every=50,
        weight_every=10,
        update_every=10,
        exact_nonfinite=False,
        memory_every=200,
    ),
    # forensics: everything every step, histograms included, exact NaN counts
    "full": dict(
        stats_every=1,
        capture=("act", "act_grad", "grad", "weight", "update", "opt"),
        hist_every=1,
        weight_every=1,
        update_every=1,
        exact_nonfinite=True,
        memory_every=10,
    ),
}


def _loadable_state(obj: Any) -> dict:
    """``obj.state_dict()`` in a form that ``torch.load(weights_only=True)`` can read.

    In torch 2.1 the state of ``OneCycleLR`` holds its annealing function. A function is not
    state: the scheduler that the state is loaded into has its own, so it is left out."""

    def clean(state: dict) -> dict:
        out = {k: v for k, v in state.items() if not isinstance(v, (types.FunctionType, types.MethodType))}
        if isinstance(out.get("_schedulers"), list):  # SequentialLR, ChainedScheduler
            out["_schedulers"] = [clean(s) if isinstance(s, dict) else s for s in out["_schedulers"]]
        return out

    is_scheduler = hasattr(obj, "optimizer") and (hasattr(obj, "base_lrs") or hasattr(obj, "_schedulers"))
    return clean(obj.state_dict()) if is_scheduler else obj.state_dict()


class Session:
    """Instruments one model (and its optimizer) and records a run.

    Use :func:`neuralsurgeon.inspect` rather than constructing this directly.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | Iterable[torch.optim.Optimizer] | None = None,
        *,
        run: str | None = None,
        runs_dir: str | os.PathLike | None = None,
        profile: str = "standard",
        stats_every: int | None = None,
        capture: Iterable[str] | None = None,
        hist_every: int | None = None,
        weight_every: int | None = None,
        update_every: int | None = None,
        flush_every: int = 200,
        max_steps: int | None = None,
        start_step: int = 0,
        meta: dict | None = None,
        halt_on_nonfinite: bool = False,
        exact_nonfinite: bool | None = None,
        analyze: bool = True,
        verbose: bool = True,
        config: dict | None = None,
        blackbox_steps: int = 4,
        snapshot_every: int | None = None,
        keep_snapshots: int = 3,
        snapshot_frozen: str = "once",
        control: bool = True,
        stop_raises: bool = True,
        state: dict | None = None,
        expect: Iterable[str] = (),
        memory_every: int | None = None,
        watch: dict | None = None,
    ):
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {', '.join(PROFILES)}")
        prof = PROFILES[profile]
        self.profile = profile

        def pick(value: Any, key: str) -> Any:
            return prof[key] if value is None else value

        # memory breakdown on step 1 (optimizer state exists by then) and every N steps; 0 = off
        self.memory_every: int = int(pick(memory_every, "memory_every"))
        self._mem_meter: Any = None
        self._mem_pending: dict = {}
        # hooks on the wrapper run eagerly; everything else uses the inner module
        self._outer = model
        self.model, self.compiled = _unwrap_compiled(model)
        if optimizer is None:
            self.optimizers: list[torch.optim.Optimizer] = []
        elif isinstance(optimizer, torch.optim.Optimizer):
            self.optimizers = [optimizer]
        else:
            self.optimizers = list(optimizer)
        self.stats_every: int = max(1, int(pick(stats_every, "stats_every")))
        self.capture: set[str] = set(pick(capture, "capture"))
        if self.compiled and capture is None:
            # per-layer hooks inside a compiled graph break it into one graph per
            # layer; parameter-level statistics come from optimizer hooks, outside it
            self.capture -= {"act", "act_grad"}
        self.hist_every: int = max(1, int(pick(hist_every, "hist_every")))
        self.weight_every: int = max(1, int(pick(weight_every, "weight_every")))
        self.update_every: int = max(1, int(pick(update_every, "update_every")))
        self.max_steps = max_steps
        self.halt_on_nonfinite = halt_on_nonfinite
        self.exact_nonfinite = bool(pick(exact_nonfinite, "exact_nonfinite"))
        self._raw = functools.partial(S.raw, exact=self.exact_nonfinite)
        self.analyze_on_exit = analyze
        self.watch = _watch_config(watch)
        self._watch_seen: set[tuple[str, str]] = set()
        self.verbose = verbose
        self.config = dict(config or {})
        self.blackbox_steps = blackbox_steps
        self.snapshot_every = snapshot_every
        self.keep_snapshots = max(1, keep_snapshots)
        if snapshot_frozen not in ("once", "every"):
            raise ValueError("snapshot_frozen must be 'once' or 'every'")
        # "once": parameters with requires_grad=False (a LoRA base model) go to
        # snapshots/frozen-base.pt the first time and are referenced by digest after
        self.snapshot_frozen = snapshot_frozen
        self._frozen_seen: dict[str, tuple[int, int, str]] = {}
        self._frozen_base_written = False
        # Black box: references to the inputs of the last few steps. Dumped to
        # disk when a NaN/Inf appears, so the bad batch can be replayed.
        self._blackbox: collections.deque = collections.deque(maxlen=max(1, blackbox_steps))
        self._snapshots: list[Path] = []

        self.step_idx = start_step
        self.start_step = start_step
        self.extra_meta = dict(meta or {})
        # detectors whose findings are intended here (e.g. repeated_batch when
        # overfitting one batch on purpose): reported as info, not warnings
        self.expect = sorted(set([expect] if isinstance(expect, str) else expect))
        self._writer: RunWriter | None = None
        self._pending_extra: tuple[int, Path] | None = None
        # Several optimizers. A step is counted when the first of them has stepped, but the
        # iteration is over, and a snapshot of it whole, only when the others have too. Which ones
        # do so is learned from the first iteration; see _open_window.
        self._window: list[int] | None = None  # who stepped after the first optimizer; None: nothing is open
        self._usual: tuple[int, ...] | None = None  # the window of the first iteration
        self._usual_apart = False  # with a backward pass between its steps
        self._irregular = False  # a later window differed from it
        self._backwards: tuple[int, int] | None = None  # len(window) at its first and last backward pass
        self._backward_seen = False
        self._due: int | None = None  # the step whose end (_after_step) is still to come
        self._early: dict | None = None  # RNG state and buffers from before the next forward pass
        self._running_late = False  # inside an _after_step that needs _early
        self._in_after_step = False
        self._snapped: tuple[int, int, bool] | None = None  # snapshot of the open window: step, len(window), automatic
        self._held: dict | None = None  # gradients that the next backward pass adds to
        self._iteration: dict = {"complete": True, "sure": True, "after": [], "grads": True}  # of the last window
        # Backward passes, and the gradients left over at the end of an iteration; see _grads_known.
        self._passes = 0  # since the latest step of an optimizer
        self._passes_first: int | None = None  # before the very first step
        self._passes_differ = False  # there were more or fewer in a later iteration
        self._passes_beyond = False  # there were more
        self._left: dict[int, bool] = {}  # by optimizer: has it gradients left over? As in the latest window
        self._left_now: dict[int, bool] = {}  # the same for the open window
        self._left_varies = False
        self._finds_optimizers = False  # inspect() was not given any
        self._skip_ended = False  # the step that the scaler skipped is counted already
        self._unlisted: set[str] = set()
        self._handles: list[Any] = []
        self._tensor_ids: dict[tuple[str, str], int] = {}
        self._tensor_info: list[dict] = []
        self._fwd_order: dict[str, int] = {}
        self._pending: list[tuple[int, torch.Tensor, int]] = []
        self._hist_pending: dict[int, torch.Tensor] = {}
        self._scalars_pending: dict[str, Any] = {}
        self._flags: dict[str, dict] = {}
        self._prev_params: dict[int, torch.Tensor] = {}
        self._first_backward = True
        self._seen_nonfinite = False
        self._hook_time = 0.0
        self._t0 = 0.0
        self._closed = False
        self._bwd_loss: tuple[torch.Tensor, int] | None = None
        # "classification" / "binary" / "regression", from the loss's autograd graph
        self._loss_kind: str | None = None

        self.control = control
        # other stateful objects saved in snapshots: {"scheduler": sched, "scaler": scaler, ...}
        self.extra_state = dict(state or {})
        for k, obj in self.extra_state.items():
            if not (hasattr(obj, "state_dict") and hasattr(obj, "load_state_dict")):
                raise TypeError(f"state[{k!r}] needs state_dict() and load_state_dict()")
        # AMP loss scalers passed in state=: their update() ends steps the scaler skipped
        self._scalers = [o for o in self.extra_state.values() if _is_grad_scaler(o)]
        # Did the loop get to scheduler.step() before the run ended? See _unfinished.
        self._turns = {k: _Turns(o) for k, o in self.extra_state.items()}
        self._cut = False  # stop or max_steps ended the run inside optimizer.step()
        self._went_on = False  # a forward or backward pass came after the latest step
        self._scaler_updated = False
        self._scaler_used = False  # update() was called at least once
        self._amp_stepped = False  # an optimizer step ran since the last scaler.update()
        self._amp_seen: list[torch.optim.Optimizer] = []  # passed to scaler.step() since then
        self._last_stepped: Any = None
        self._amp_skipping = False  # ending a step the scaler skipped (inf/NaN gradients expected)
        self.flush_every = flush_every
        self.stop_raises = stop_raises
        self.surgeon: Surgeon | None = None
        self._param_name: dict[int, str] = {id(p): n for n, p in self.model.named_parameters()}
        self._module_name: dict[int, str] = {id(m): n for n, m in self.model.named_modules()}
        self._primary_opt: weakref.ref | None = None
        # layout ('first'/'last') of the last Conv/Linear/... seen in this forward pass,
        # to find the channel dim of activations (see _stats.channel_dim_for)
        self._layout: str | None = None

        # Last, so that a refused argument leaves no directory behind
        runs_dir = Path(runs_dir or os.environ.get("NEURALSURGEON_RUNS", "runs"))
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = run or f"{type(model).__name__}-{stamp}"
        from . import distributed as D

        # data-parallel: one run per rank under a directory the ranks agree on
        dpath, name, self.dist = D.setup(runs_dir, name, _slug(name))
        if dpath is not None:
            self.path = dpath
        else:
            self.path = claim_dir(runs_dir, _slug(name))
        self.name = name

    # ------------------------------------------------------------------ setup
    def start(self) -> Session:
        """Install hooks and begin recording. Returns self; `with` calls this for you."""
        self._writer = RunWriter(self.path, flush_every=self.flush_every, on_flush=self._write_live_meta)
        self._t0 = time.time()
        from .surgery import Surgeon

        self.surgeon = surgeon = Surgeon(
            self.model, session=self, control_dir=self.path / "control" if self.control else None, dist=self.dist
        )
        if self.dist is not None:
            self.dist.join()
            if self.dist.problem:
                self._writer.add_event(0, "distributed", problem=self.dist.problem)
        model = self.model

        if self.capture & {"act", "act_grad"}:
            for name, mod in model.named_modules():
                if len(list(mod.children())) == 0 and mod is not model:
                    self._handles.append(mod.register_forward_hook(self._make_fwd_hook(name, mod)))
        self._root_act_hook = self._make_fwd_hook("<output>", model)
        self._fwd_order["<input>"] = -1
        outer = self._outer
        self._handles.append(outer.register_forward_pre_hook(self._root_pre_hook, with_kwargs=True))
        for sc in self._scalers:
            self._handles += _wrap_scaler(sc, self)
        self._handles.append(outer.register_forward_hook(self._root_fwd_hook))

        # Probe parameters for the "gradients not cleared" check. Tensor hooks
        # on a leaf run before the incoming gradient is accumulated into .grad.
        probes = [p for p in model.parameters() if p.requires_grad][:3]
        for p in probes:
            self._handles.append(p.register_hook(self._make_probe_hook(p)))

        from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

        self._finds_optimizers = not self.optimizers
        if self.optimizers:
            for opt in self.optimizers:
                self._handles.append(opt.register_step_pre_hook(self._opt_pre))
                self._handles.append(opt.register_step_post_hook(self._opt_post))
            self._handles.append(register_optimizer_step_post_hook(self._opt_post_unlisted))
        else:
            # No optimizer given: watch every optimizer, keep the ones that own
            # this model's parameters.
            self._handles.append(register_optimizer_step_pre_hook(self._opt_pre_global))
            self._handles.append(register_optimizer_step_post_hook(self._opt_post_global))

        self._patch_backward()
        _restore_step_hooks()
        self._write_live_meta()
        surgeon.boundary(self.step_idx)  # commands sent before training started
        with _PATCH_LOCK:
            _OPEN.append(self)
        _thread_stack().append(self)
        if self.verbose:
            print(f"[neuralsurgeon] recording run '{self.name}' -> {self.path}")
        return self

    def close(self, exc: BaseException | None = None) -> None:
        """Remove hooks, flush data, write meta.json and run the analysis.

        Idempotent. `exc` records why training stopped, if it crashed.
        """
        if self._closed:
            return
        self._closed = True
        if self._mem_meter is not None:
            self._mem_meter.__exit__(None, None, None)
            self._mem_meter = None
        self._close_last_window(exc)
        if self._pending or self._scalars_pending:
            self._end_step(partial=True)  # forward without optimizer step
        self._unpatch_backward()
        self._flush_extra_state(self._unfinished(exc))
        if self.surgeon is not None:
            # The heartbeat stays until meta.json says that the run has ended: without it, an
            # analysis would take the run for a dead one and save findings about a part of it.
            self.surgeon.close(keep_heartbeat=True)
        for h in self._handles:
            with contextlib.suppress(Exception):
                h.remove()
        self._handles.clear()
        with _PATCH_LOCK:
            if self in _OPEN:
                _OPEN.remove(self)
        for st in (_thread_stack(), getattr(self, "_start_stack", [])):
            if self in st:
                st.remove(self)
        w = self._writer
        assert w is not None
        for type_, f in self._flags.items():
            w.add_event(f["step"], type_, count=f["count"], last_step=f["last_step"], **f["data"])
        self._finalize_tensor_order()
        w.close()  # first: what it could not write has to be in meta.json
        try:
            w.write_json("tensors.json", self._tensor_info)
            if self.surgeon is not None:
                self.surgeon.heartbeat()  # the last one may be old: a long evaluation, a slow disk
            # Someone may have analyzed the live run: that must not speak for the whole one.
            (self.path / "findings.json").unlink(missing_ok=True)
            w.write_json("meta.json", self._meta("error" if exc is not None else "ok", exc))
            # Again: an analysis that wrote in between still saw a running run. A later one sees that it ended.
            with contextlib.suppress(OSError):
                (self.path / "findings.json").unlink(missing_ok=True)
        except OSError as e:  # the training is done and must not fail here; the run stays "running"
            print(f"[neuralsurgeon] run '{self.name}' is incomplete, its last metadata could not be written: {e!r}")
            return
        finally:
            if self.surgeon is not None:
                self.surgeon.end_heartbeat()
        if self.analyze_on_exit:
            from .analysis import analyze, format_findings

            try:
                findings = analyze(self.path)
            except OSError as e:
                print(f"[neuralsurgeon] could not write findings.json: {e!r}")
                findings = analyze(self.path, write=False)
            if self.verbose:
                print(
                    format_findings(
                        findings, header=f"[neuralsurgeon] run '{self.name}': {self.step_idx} steps", run=self.path
                    )
                )
                print(f"[neuralsurgeon] inspect it with:  neuralsurgeon open {self.path.parent}")

    def _meta(self, status: str, exc: BaseException | None = None) -> dict:
        return {
            "format_version": FORMAT_VERSION,
            "name": self.name,
            "created": datetime.fromtimestamp(self._t0).isoformat(timespec="seconds"),
            "duration_s": time.time() - self._t0,
            "hook_time_s": self._hook_time,
            "steps": self.step_idx,
            "model": type(self.model).__name__,
            "num_params": int(sum(p.numel() for p in self.model.parameters())),
            "optimizer": type(self.optimizers[0]).__name__ if self.optimizers else None,
            "torch": torch.__version__,
            "python": sys.version.split()[0],
            "config": self.config,
            "start_step": self.start_step,
            **self.extra_meta,
            "status": status,
            "error": repr(exc) if exc is not None else None,
            "hist_every": self.hist_every,
            "profile": self.profile,
            "compiled": self.compiled,
            "loss_kind": self._loss_kind,
            "expect": self.expect,
            **(
                {"rank": self.dist.rank, "world_size": self.dist.world_size, "coordinated": self.dist.store is not None}
                if self.dist is not None
                else {}
            ),
            "exact_nonfinite": self.exact_nonfinite,
            "memory_every": self.memory_every,
            "grad_scaler": bool(self._scalers),
            "pid": os.getpid(),
            "dropped_records": dict(self._writer.dropped) if self._writer is not None else None,
        }

    def _write_live_meta(self) -> None:
        """Keep meta.json/tensors.json current so a running run can be opened."""
        try:
            w = self._writer
            if w is None:
                return
            self._finalize_tensor_order()
            w.write_json("tensors.json", self._tensor_info)
            w.write_json("meta.json", self._meta("running"))
        except Exception:
            pass

    # ----------------------------------------------------------- public api
    def add_state(self, **state: Any) -> None:
        """Register more stateful objects (``state_dict()`` / ``load_state_dict()``),
        as ``state=`` does: saved with snapshots, and an AMP ``GradScaler`` is
        tracked (loss scale, skipped steps, the unscaled loss). For objects
        created after the session started."""
        for k, obj in state.items():
            if not (hasattr(obj, "state_dict") and hasattr(obj, "load_state_dict")):
                raise TypeError(f"state[{k!r}] needs state_dict() and load_state_dict()")
            self.extra_state[k] = obj
            self._turns[k] = _Turns(obj)
            if _is_grad_scaler(obj) and obj not in self._scalers:
                self._scalers.append(obj)
                if self._writer is not None and not self._closed:
                    self._handles += _wrap_scaler(obj, self)

    def log(self, **values: float | torch.Tensor) -> None:
        """Log scalar values (loss, accuracy, ...) for the current step.

        ``optimizer.step()`` ends a step: what is logged after it belongs to the next one,
        so log before it. A key logged twice in a step keeps the last value."""
        for k, v in values.items():
            self._scalars_pending[k] = v.detach() if isinstance(v, torch.Tensor) else float(v)

    def step(self) -> None:
        """End a step manually (inference, or loops without an optimizer)."""
        self._end_step(explicit=True)

    CADENCE = ("stats_every", "hist_every", "weight_every", "update_every")

    def set_cadence(self, **every: int) -> dict[str, int]:
        """Change how often each kind of data is recorded (``stats_every``,
        ``hist_every``, ``weight_every``, ``update_every``) from the next step
        on. Returns the previous values, for `restore_cadence`."""
        unknown = set(every) - set(self.CADENCE)
        if unknown:
            raise ValueError(f"unknown cadence {sorted(unknown)}; one of {self.CADENCE}")
        prev = {k: getattr(self, k) for k in every}
        for k, v in every.items():
            if int(v) < 1:
                raise ValueError(f"{k} must be >= 1, got {v!r}")
            setattr(self, k, int(v))
        return prev

    def restore_cadence(self, saved: dict[str, int]) -> None:
        """Put back the values `set_cadence` returned."""
        self.set_cadence(**saved)

    def emit_event(self, step: int | None, type_: str, **data: Any) -> None:
        """Add an event to the run's timeline (``events.jsonl``); a no-op
        before `start` or after `close`. ``step`` defaults to the current step."""
        if self._writer is not None and not self._writer.closed:
            self._writer.add_event(self.step_idx if step is None else step, type_, **data)

    def flush(self) -> None:
        """Hand everything recorded so far to the writer thread."""
        if self._writer is not None and not self._writer.closed:
            self._writer.flush()

    def _watch_check(self, step: int) -> None:
        """Run the detectors on what is recorded so far; on a new finding at or
        above ``watch["severity"]``, log it and (``pause``) hold training at
        this boundary until a ``resume``, ``stop`` or the timeout."""
        from .analysis import analyze

        t0 = time.perf_counter()
        watch = self.watch
        assert self._writer is not None and watch is not None
        self._writer.flush()
        self._write_live_meta()  # tensors.json must list every tensor the flushed stats name
        self._writer.drain(timeout=30.0)
        try:
            found = analyze(self.path, write=False)
        except Exception as e:  # watching must never take training down
            self._writer.add_event(step, "watch_error", error=repr(e))
            return
        rank = {"info": 0, "warning": 1, "error": 2}
        need = rank[watch["severity"]]
        new = []
        for f in found:
            key = (f.get("detector", ""), f.get("title", ""))
            if rank.get(f.get("severity", "info"), 0) >= need and key not in self._watch_seen:
                if watch["detectors"] and f.get("detector") not in watch["detectors"]:
                    continue
                self._watch_seen.add(key)
                new.append(f)
        self._hook_time += time.perf_counter() - t0
        if not new:
            return
        brief = [{"detector": f.get("detector"), "severity": f.get("severity"), "title": f.get("title")} for f in new]
        self._writer.add_event(step, "watch_finding", findings=brief, paused=bool(watch["pause"]))
        if self.verbose:
            for b in brief:
                print(f"[neuralsurgeon] watch, step {step}: {b['severity']}: {b['title']}")
        if all(f.get("detector") == "lost_records" for f in new) and not watch["detectors"]:
            return  # says something about the recording, not the training: no reason to hold it
        if watch["pause"] and self.surgeon is not None and not self.surgeon.paused:
            self.surgeon.pause_for_review(step, brief, timeout=watch["timeout"], on_timeout=watch["on_timeout"])

    # ------------------------------------------------------------ internals
    def _tid(self, name: str, kind: str, module: str = "", module_type: str = "", shape=(), dtype=None) -> int:
        key = (name, kind)
        tid = self._tensor_ids.get(key)
        if tid is None:
            tid = len(self._tensor_info)
            self._tensor_ids[key] = tid
            self._tensor_info.append(
                {
                    "id": tid,
                    "name": name,
                    "kind": kind,
                    "module": module,
                    "module_type": module_type,
                    "order": self._fwd_order.get(module, 10**6),
                    "shape": list(shape),
                    "dtype": str(dtype).replace("torch.", "") if dtype is not None else None,
                }
            )
        return tid

    def _accumulate(self, tid: int, v: torch.Tensor, numel: int) -> None:
        self._pending.append((tid, v, numel))

    def _hist(self, tid: int, x: torch.Tensor) -> None:
        if self.step_idx % self.hist_every != 0:
            return
        h = S.log_hist(x)
        prev = self._hist_pending.get(tid)
        self._hist_pending[tid] = h if prev is None else prev + h

    def _flag(self, type_: str, **data: Any) -> None:
        f = self._flags.get(type_)
        if f is None:
            self._flags[type_] = {"step": self.step_idx, "last_step": self.step_idx, "count": 1, "data": data}
            if self.verbose:
                print(f"[neuralsurgeon] step {self.step_idx}: {type_.replace('_', ' ')} {data if data else ''}")
        else:
            f["count"] += 1
            f["last_step"] = self.step_idx

    def _recording(self) -> bool:
        return self.step_idx % self.stats_every == 0 and (torch.is_grad_enabled() or not self.optimizers)

    def _make_fwd_hook(self, name: str, mod: nn.Module):
        mtype = type(mod).__name__
        dead = S.dead_kind(mod)
        sat = S.sat_kind(mod)

        want_act = "act" in self.capture
        want_grad = "act_grad" in self.capture

        layout = S.layout_of(mod)

        def hook(module, inputs, output):
            if not (want_act or want_grad) or not self._recording():
                return
            t0 = time.perf_counter()
            prev_layout = self._layout
            if layout is not None:
                self._layout = layout
            out = _first_tensor(output)
            if out is not None and out.is_floating_point():
                if name not in self._fwd_order:
                    self._fwd_order[name] = len(self._fwd_order)
                    for info in self._tensor_info:
                        if info["module"] == name:
                            info["order"] = self._fwd_order[name]
                if want_act:
                    v = self._raw(
                        out,
                        dead=S.dead_fraction(out, S.channel_dim_for(module, out, prev_layout)) if dead else None,
                        sat=S.saturated_fraction(out, sat) if sat else None,
                    )
                    tid = self._tid(name, "act", name, mtype, out.shape, out.dtype)
                    self._accumulate(tid, v, out.numel())
                    self._hist(tid, out)
                if want_grad and out.requires_grad and torch.is_grad_enabled():
                    gtid = self._tid(name, "act_grad", name, mtype, out.shape, out.dtype)

                    def ghook(g, gtid=gtid):
                        t1 = time.perf_counter()
                        self._accumulate(gtid, self._raw(g, zeros=False), g.numel())
                        self._hist(gtid, g)
                        self._hook_time += time.perf_counter() - t1

                    with contextlib.suppress(RuntimeError):
                        out.register_hook(ghook)
            self._hook_time += time.perf_counter() - t0

        return hook

    def _root_fwd_hook(self, module, inputs, output):
        if self._mem_meter is not None:
            self._mem_end()
        if not self._recording():
            return
        loss = _loss_of(output)
        # the model's own output (logits, ...), recorded like a layer; a Hugging Face
        # ModelOutput carries both the loss and the logits
        if len(self._fwd_order) > 0 and (loss is None or _first_tensor(output) is not loss):
            self._root_act_hook(module, inputs, output)
        if loss is not None and "loss" not in self._scalars_pending:
            self._scalars_pending["loss"] = loss.detach()
            if self._loss_kind is None and loss.grad_fn is not None and self.step_idx < 5:
                self._loss_kind = _loss_kind(loss)

    def _make_probe_hook(self, p: torch.Tensor):
        def hook(grad):
            if self._first_backward:
                self._first_backward = False
                if self.step_idx > 0 and p.grad is not None and self.step_idx % self.stats_every == 0:
                    t0 = time.perf_counter()
                    if bool(p.grad.detach().abs().max() > 0):
                        self._flag("grads_not_cleared", param=self._param_name.get(id(p), "?"))
                    self._hook_time += time.perf_counter() - t0
            return None

        return hook

    def _owns(self, opt: torch.optim.Optimizer) -> bool:
        for g in opt.param_groups:
            for p in g["params"]:
                if id(p) in self._param_name:
                    return True
        return False

    def _opt_pre_global(self, opt, args, kwargs):
        if self._owns(opt):
            return self._opt_pre(opt, args, kwargs)
        return None

    def _opt_post_global(self, opt, args, kwargs):
        if self._owns(opt):
            self._opt_post(opt, args, kwargs)

    def _opt_post_unlisted(self, opt, args, kwargs):
        """An optimizer that `inspect` was not given: snapshots lack its state, which has to be said."""
        if any(o is opt for o in self.optimizers) or not self._owns(opt):
            return
        kind = type(opt).__name__
        if kind not in self._unlisted:
            self._unlisted.add(kind)
            self.emit_event(None, "unlisted_optimizer", optimizer=kind)

    def _is_primary(self, opt) -> bool:
        if self._primary_opt is None:
            self._primary_opt = weakref.ref(opt)
            if not self.optimizers:
                self.optimizers = [opt]
        return self._primary_opt() is opt

    # Where an iteration ends, with several optimizers. The first optimizer's step ends the step of
    # the run; everything up to its next one is the window of that step. Only then is it certain
    # which optimizers stepped in it, but by then the next forward pass has moved the random state
    # and the buffers. So: when the window is that of the first iteration, _after_step runs right
    # there; otherwise it runs late, with a copy of what a forward pass changes.
    #
    # A step in the window may also belong to the next iteration (`B, A` rather than `A, B`). It does
    # not if no backward pass came between it and the first optimizer's step. Otherwise, if every
    # window is like the first, which began with the training, it does not either. If they differ,
    # nothing here can tell, for the windows before as well: the snapshot says whether it is `sure`
    # by itself, the event `optimizer_order` that the windows differ, and load_snapshot warns.
    #
    # Backward passes after the last step of a window belong to the next iteration, unless this one
    # goes on after that step: a generator that adds up its gradients and does not step this time.
    # Then the gradients (and the random state, and the buffers) of the snapshot are not those of
    # the end. See _grads_known.

    def _open_window(self, step: int) -> None:
        """The first optimizer has stepped."""
        self._window, self._snapped, self._held, self._backwards = [], None, None, None
        self._passes, self._left_now = 0, {}
        if len(self.optimizers) > 1 and self._usual != ():
            self._due = step
            self._keep_early()
        else:
            self._after_step(step)

    def _other_stepped(self, opt: torch.optim.Optimizer) -> None:
        """Another optimizer than the first has stepped (or its scaler skipped the step)."""
        self._passes, self._left_now = 0, {}
        self._went_on = self._scaler_updated = False
        i = next((i for i, o in enumerate(self.optimizers) if o is opt), None)
        if i is None:  # inspect() was not given any optimizer, and this is a new one
            i = len(self.optimizers)
            self.optimizers.append(opt)
        if self._window is None:
            return
        self._window.append(i)
        self._held = None
        if self._due is None:
            if self._snapped is not None:
                self._keep_early()  # the snapshot will be written again
        elif tuple(self._window) == self._usual and self._apart(len(self._window)) == self._usual_apart:
            step, self._due, self._early = self._due, None, None
            self._after_step(step)
        else:
            self._keep_early()

    def _keep_early(self) -> None:
        """Copy what the next forward pass changes: the random state, and all in the model but parameters."""
        due = self._snapped is not None or self._on_schedule(self._due)
        if not (due or self._usual is None or self._irregular):
            self._early = None  # the usual case: the other optimizers are about to step
            return
        params = {p.data_ptr() for p in self.model.parameters() if p.numel()}
        rest = {
            k: v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
            for k, v in self.model.state_dict().items()
            if not (isinstance(v, torch.Tensor) and v.numel() and v.data_ptr() in params)
        }
        self._early = {"rng": capture_rng_state(), "model": rest}

    def _snapshot_open(self) -> bool:
        if len(self.optimizers) < 2:
            return False
        return self._snapped is not None or self._on_schedule(self._due)

    def _on_schedule(self, step: int | None) -> bool:
        return step is not None and bool(self.snapshot_every) and step % (self.snapshot_every or 1) == 0

    def _held_grads(self) -> dict:
        """What the next backward pass adds to: the gradients that are not cleared by then."""
        out: dict[int, dict[int, torch.Tensor]] = {}
        for i, o in enumerate(self.optimizers):
            ps = [p for g in o.param_groups for p in g["params"]]
            out[i] = {
                j: p.grad.detach().cpu().clone()
                for j, p in enumerate(ps)
                if p.grad is not None and _any_nonzero(p.grad)
            }
        return out

    def _note_left(self) -> None:
        """The first backward pass after a step: what it adds to was left over by the iteration before."""
        if self._snapshot_open():
            self._held = self._held_grads()
        for i, o in enumerate(self.optimizers):
            grads = [p.grad for g in o.param_groups for p in g["params"] if p.grad is not None]
            if not grads:
                self._left_now[i] = False
            elif self._held is not None:
                self._left_now[i] = bool(self._held[i])
            elif self._usual is None:  # looking at the values costs time: only in the first window
                self._left_now[i] = any(map(_any_nonzero, grads))

    def _waiting(self, seq: Iterable[int]) -> bool:
        """Is there an optimizer that did not step in the window?"""
        return any(i not in seq and not self._is_primary(o) for i, o in enumerate(self.optimizers))

    def _grads_known(self, seq: tuple[int, ...], exc: bool = False, ended: bool = False) -> bool | None:
        """Is the end of the window just before the first backward pass that followed its last step?

        The passes before the very first step are what an iteration needs to begin with. If there
        are more between two iterations, the first of them belong to the older one, or the newer
        one is longer: nothing tells. None: in doubt only if the event `backward_passes` says that
        their number varies. Not if all optimizers step together after the passes: that is plain
        accumulation. ``ended``: with the window, the run has ended.
        """
        plain = not (self._waiting(seq) or self._apart(len(seq)))
        if ended:
            if self._passes and not (plain or exc):
                self._passes_vary()  # nothing followed that these passes could have begun
                return False
            return False if self._passes_beyond else None if self._passes and not plain else True
        first = 1 if self._passes_first is None else self._passes_first
        if self._passes != first:
            self._passes_vary()
        if self._passes > first:
            self._passes_beyond = True
            return False
        return True if plain or self._passes < 2 else None

    def _apart(self, steps: int) -> bool:
        """Did a backward pass come before the last of these steps in the window?"""
        return self._backwards is not None and self._backwards[0] < steps

    def _passes_vary(self) -> None:
        if not self._passes_differ:
            self._passes_differ = True
            self.emit_event(None, "backward_passes", differs=True)

    def _so_far(self) -> dict:
        """What is known of the iteration that a snapshot taken now belongs to."""
        if self._window is None:
            return self._iteration
        seq = tuple(self._window)
        complete = seq == self._usual and not self._irregular and not self._waiting(seq)
        return {
            "complete": complete,
            "sure": False,
            "after": list(seq),
            "grads": not (self._passes_beyond or self._left_varies),
        }

    def _left_so_far(self) -> dict:
        """The gradients to put in a snapshot: those that will be left over when its iteration ends.

        The loop may be about to clear some of them. It is taken to clear those that it cleared
        in the iteration before. The sidecar, written later, has what was really left."""
        if self._window is None:
            return self._held or {}
        return {i: g for i, g in self._held_grads().items() if g and self._left.get(i, True)}

    def _before_first(self, closure: bool = False) -> None:
        """The first optimizer is about to step: whatever came before is complete."""
        if self._window and not closure and self._backwards and self._backwards[1] < len(self._window):
            self._order_differs()  # the last step in the window used the gradients that this one will: `B, A`
        for t in self._turns.values():
            t.before_step()
        if self._passes_first is None:  # a closure makes its passes later; without one, some must have been missed
            self._passes_first = self._passes if self._passes or closure else 1
        if closure and self._window is not None and not self._passes and len(self.optimizers) > 1:
            self._note_left()
        try:
            self._close_window(closure=closure)
        except _MaxStepsReached:  # the step that has begun does not happen
            for pending in (self._pending, self._hist_pending, self._scalars_pending, self._prev_params):
                pending.clear()
            self._bwd_loss = None
            raise
        self._flush_extra_state()

    def _close_window(
        self, complete: bool | None = None, late: bool = True, closure: bool = False, exc: bool = False
    ) -> None:
        if self._window is None:
            return
        seq = tuple(self._window)
        grads = self._grads_known(seq, exc, ended=not late)
        for i, left in self._left_now.items():
            self._left_varies |= self._left.setdefault(i, left) != left
            self._left[i] = left
        if self._usual is None:
            self._usual, self._usual_apart = seq, self._apart(len(seq))
        elif seq != self._usual or self._apart(len(seq)) != self._usual_apart:
            self._order_differs()
        together = self._backward_seen and not self._apart(len(seq))
        sure = not seq or together
        if complete is None:
            complete = sure or not self._irregular
        if self._snapshot_open():
            if self._held is None:  # no backward pass was seen since
                self._held = self._held_grads()
                if late and not closure:  # but there may have been one: these are not what it found
                    waiting = any(
                        g for i, g in self._held.items() if i not in seq and not self._is_primary(self.optimizers[i])
                    )
                    complete, self._held = complete and not waiting, None
            if self._due is not None and self._early is None:
                complete = False
        self._window = None
        self._iteration = {"complete": complete, "sure": sure and complete, "after": list(seq), "grads": grads}
        snapped = self._snapped
        if self._due is not None:
            step, self._due = self._due, None
            self._running_late = True
            try:
                if late:
                    self._after_step(step)
                elif self._on_schedule(step):
                    self._try_snapshot(step)
            finally:
                self._running_late = False
                self._early = None
        elif snapped is not None and len(seq) > snapped[1]:  # taken before this window was complete
            step, _, automatic = snapped
            self._running_late = True
            if not automatic or not self._try_snapshot(step):
                self._iteration.update(complete=False, sure=False)
            self._running_late = False
            self._early = None

    def _close_last_window(self, exc: BaseException | None) -> None:
        """The run ends: is the iteration of the last step complete?"""
        if self._window is None:
            return
        seq = tuple(self._window)
        if exc is not None:
            complete = seq == self._usual and not (seq and self._irregular)
            if not complete:
                if self._on_schedule(self._due):
                    self.emit_event(self._due, "snapshot_skipped", reason="the run ended within the iteration")
                self._due = None  # half an iteration: the snapshot before it is worth more
                self._early = None
            if self._snapped is not None:
                self._snapped = (self._snapped[0], len(seq), True)  # leave the file as it is
            self._close_window(complete, late=False, exc=True)
        else:
            if not seq and self._usual:
                # `A, B` ends with B. This run ended with A: the order was `B, A`, B left out at first
                self._order_differs()
            self._close_window(late=False)

    def _order_differs(self) -> None:
        if self._irregular:
            return
        self._irregular = True
        self.emit_event(None, "optimizer_order", differs=True)
        if self.verbose and self.snapshot_every:
            print(
                "[neuralsurgeon] the optimizers do not step in the same order in every iteration: some snapshots "
                "may hold a step too many (load_snapshot says which)"
            )

    def _opt_pre(self, opt, args, kwargs):
        # optimizer.step(closure) (Lightning, LBFGS) runs forward and backward
        # inside step(), after this hook: read the gradients once the closure ran.
        # `args` starts with the optimizer itself: step(self, closure=None).
        closure = kwargs.get("closure") if kwargs else None
        pos = None
        if closure is None:
            for i, a in enumerate(args):
                if a is not opt and callable(a):
                    closure, pos = a, i
                    break
        if self._is_primary(opt):
            self._before_first(closure is not None)
        if closure is not None:

            def wrapped():
                result = closure()
                self._collect_grads(opt)
                return result

            if pos is None:
                return args, {**kwargs, "closure": wrapped}
            return (*args[:pos], wrapped, *args[pos + 1 :]), kwargs
        self._collect_grads(opt)
        return None

    def _collect_grads(self, opt):
        t0 = time.perf_counter()
        if self.surgeon is not None:
            self.surgeon.before_step(opt)
        if self.step_idx % self.stats_every:
            # Nothing is recorded this step. Mode and missing-gradient problems
            # persist across steps, so checking on recording steps is enough.
            self._hook_time += time.perf_counter() - t0
            return
        want = "grad" in self.capture
        track_update = "update" in self.capture and self.step_idx % (self.update_every * self.stats_every) == 0
        model = self.model
        if not model.training:
            self._flag("eval_mode_during_training", module="<root>")
        else:
            bad = [
                n or "<root>"
                for n, m in model.named_modules()
                if not m.training and isinstance(m, (nn.modules.dropout._DropoutNd, nn.modules.batchnorm._BatchNorm))
            ]
            if bad:
                self._flag("eval_mode_during_training", module=bad[0], modules=bad[:20])

        missing = []
        sq = None
        for g in opt.param_groups:
            for p in g["params"]:
                name = self._param_name.get(id(p))
                if name is None or not p.requires_grad:
                    continue
                module = name.rsplit(".", 1)[0] if "." in name else ""
                if p.grad is None:
                    missing.append(name)
                    continue
                if track_update:
                    self._prev_params[id(p)] = p.detach().clone()
                if not want:
                    continue
                v = self._raw(p.grad)
                tid = self._tid(name, "grad", module, "param", p.shape, p.grad.dtype)
                self._accumulate(tid, v, p.numel())
                self._hist(tid, p.grad)
                sq = v[1] if sq is None else sq + v[1]
        if missing:
            self._flag("params_without_grad", params=missing[:50], count_params=len(missing))
        if sq is not None:
            self._scalars_pending["grad_norm"] = sq.sqrt()
        self._hook_time += time.perf_counter() - t0

    @torch.no_grad()
    def _opt_post(self, opt, args, kwargs):
        t0 = time.perf_counter()
        primary = self._is_primary(opt)
        if self.surgeon is not None:
            self.surgeon.after_step(opt)
        do_w = self.step_idx % (self.weight_every * self.stats_every) == 0 and "weight" in self.capture
        do_opt = do_w and "opt" in self.capture
        for g in opt.param_groups if (do_w or self._prev_params) else ():
            eps = g.get("eps")
            betas = g.get("betas")
            for p in g["params"]:
                name = self._param_name.get(id(p))
                if name is None:
                    continue
                module = name.rsplit(".", 1)[0] if "." in name else ""
                prev = self._prev_params.pop(id(p), None)
                if prev is not None:
                    d = p.detach() - prev
                    v = self._raw(d, upd=d.norm() / p.detach().norm().clamp_min(1e-12), zeros=False)
                    self._accumulate(self._tid(name, "update", module, "param", p.shape), v, p.numel())
                if do_w:
                    self._accumulate(
                        self._tid(name, "weight", module, "param", p.shape, p.dtype),
                        self._raw(p, zeros=False),
                        p.numel(),
                    )
                    st = opt.state.get(p, {}) if do_opt else {}
                    vv = st.get("exp_avg_sq")
                    if isinstance(vv, torch.Tensor) and eps is not None and betas is not None:
                        step = st.get("step", 1)
                        step = float(step.item() if isinstance(step, torch.Tensor) else step)
                        bc2 = 1.0 - betas[1] ** max(step, 1.0)
                        denom = (vv / bc2).sqrt_()
                        used = vv > 0  # elements that never got a gradient are not "eps-dominated"
                        small = torch.count_nonzero((denom < 10 * eps).logical_and_(used))
                        ef = small / torch.count_nonzero(used).clamp_min(1)
                        self._accumulate(
                            self._tid(name, "opt", module, "param", p.shape),
                            self._raw(denom, eps=ef, zeros=False),
                            p.numel(),
                        )
        if primary:
            lr = opt.param_groups[0].get("lr")
            if lr is not None:
                self._scalars_pending.setdefault("lr", float(lr))
        if primary and self._mem_pending:
            self._mem_finish()
        self._hook_time += time.perf_counter() - t0
        self._last_stepped = opt
        if primary:
            self._amp_stepped = True
            self._end_step()
        else:
            self._other_stepped(opt)

    def _around_scaler_step(self, opt: Any, step: Any) -> Any:
        """``scaler.step(opt)``: an optimizer whose step the scaler skips had its turn as well."""
        known = any(o is opt for o in self.optimizers)
        if self._closed or not (known or (self._finds_optimizers and self._owns(opt))):
            return step()
        self._amp_seen.append(opt)
        primary = self._is_primary(opt)
        if primary:
            self._before_first()
        self._last_stepped = None
        out = step()
        if self._last_stepped is opt:
            return out
        if not primary:
            self._other_stepped(opt)
        elif len(self.optimizers) > 1:  # count it now, not in update(): the others may step before or after that
            self._scalars_pending["amp/skipped"] = 1.0
            self._amp_skipping = self._skip_ended = True
            try:
                self._end_step()
            finally:
                self._amp_skipping = False
        return out

    def _after_scaler_update(self, scaler) -> None:
        """Called after GradScaler.update(): record the scale, and end a skipped step.

        GradScaler.step() does not call optimizer.step() when it finds inf/NaN
        gradients, so without this a skipped step would merge into the next one.
        """
        if self._closed or self._writer is None:
            return
        self._scaler_updated = self._scaler_used = True
        ended, self._skip_ended = self._skip_ended, False
        skipped = not (self._amp_stepped or ended)
        self._amp_stepped = False
        seen, self._amp_seen = self._amp_seen, []
        if skipped and seen and not any(self._is_primary(o) for o in seen):
            return  # an update() for the other optimizers only: the step has been counted
        if skipped:
            if not (self._pending or self._bwd_loss is not None or self._scalars_pending):
                return  # update() without any backward since the last step: nothing to end
            self._scalars_pending["amp/skipped"] = 1.0
            self._amp_skipping = True
            try:
                self._end_step(explicit=True)
            finally:
                self._amp_skipping = False
        elif not ended:
            self._writer.add_scalar(self.step_idx - 1, "amp/skipped", 0.0)
        step = self.step_idx - 1
        if skipped or ended or step % self.stats_every == 0:
            with contextlib.suppress(Exception):
                self._writer.add_scalar(step, "amp/scale", float(scaler.get_scale()))

    def log_labels(self, labels: torch.Tensor, input_ids: torch.Tensor | None = None, ignore_index: int = -100) -> None:
        """Record statistics of this step's target labels (on recording steps).

        Called automatically when the model's forward gets ``labels=`` (the
        Hugging Face convention, with ``input_ids=`` when present); call it
        yourself in loops that pass targets to the loss instead. Recorded:
        the share of labels equal to ``ignore_index``, the share and value of
        the most common other label, and how often labels equal ``input_ids``
        at the same position. No host synchronization, except on Apple
        Silicon (MPS), where the most common label is found on the CPU
        because MPS has no ``mode`` kernel.
        """
        if not self._recording() or not isinstance(labels, torch.Tensor):
            return
        if labels.is_floating_point() or labels.is_complex() or labels.numel() == 0:
            return
        with torch.no_grad():
            lab = labels.detach().reshape(-1)
            ign = lab == ignore_index
            valid = (~ign).sum().clamp_min(1)
            p = self._scalars_pending
            p["labels/ignored"] = ign.float().mean()
            p["labels/sequence"] = float(labels.dim() >= 2 and labels.shape[-1] > 1)  # token labels, not one per sample
            # mode over the non-ignored labels: ignored ones become unique values, never the mode
            uniq = -(2**31) + torch.arange(lab.numel(), device=lab.device, dtype=lab.dtype)
            masked = torch.where(ign, uniq, lab)
            if masked.device.type == "mps":  # no aten::mode kernel on MPS
                top = torch.mode(masked.cpu()).values.to(lab.device)
            else:
                top = torch.mode(masked).values
            p["labels/top_share"] = ((lab == top) & ~ign).sum() / valid
            p["labels/top_value"] = top
            if isinstance(input_ids, torch.Tensor) and input_ids.shape == labels.shape:
                same = (lab == input_ids.detach().reshape(-1)) & ~ign
                p["labels/same_as_input"] = same.sum() / valid

    def _end_step(self, *, explicit: bool = False, partial: bool = False) -> None:
        """Record the step. ``explicit``: the iteration is known to be over. ``partial``: at the
        end of the run, what was recorded of a step that no optimizer finished."""
        w = self._writer
        if w is None:
            return
        if explicit:
            self._close_window()
        t0 = time.perf_counter()
        step = self.step_idx
        if self._pending:
            tids = np.array([p[0] for p in self._pending])
            numel = np.array([p[2] for p in self._pending], np.float64)
            vecs = [p[1] for p in self._pending]
            if len({v.device for v in vecs}) == 1:
                raws = torch.stack(vecs).cpu().numpy()  # the single device->host copy per step
            else:
                raws = torch.stack([v.cpu() for v in vecs]).numpy()
            ids, raws, numel = S.combine(tids, raws, numel)
            vals = S.finalize(raws, numel)
            w.add_stats(step, ids, vals)
            self._check_nonfinite(step, [int(i) for i in ids], vals)
        for tid, h in self._hist_pending.items():
            w.add_hist(step, tid, h.cpu().numpy())
        if self._bwd_loss is not None:
            if "loss" not in self._scalars_pending:
                self._scalars_pending["loss"] = self._bwd_loss[0] / self._bwd_loss[1]
            self._bwd_loss = None
        for k, val in _scalars_to_host(self._scalars_pending).items():
            w.add_scalar(step, k, val)
        loss = self._scalars_pending.get("loss")
        self._pending.clear()
        self._hist_pending.clear()
        self._scalars_pending.clear()
        self._first_backward = True
        w.end_step()
        self.step_idx += 1
        if not partial:
            self._cut = self._went_on = False
            self._scaler_updated = self._scaler_updated and explicit  # explicit: a step ended by update()
            for t in self._turns.values():
                t.after_step()
        self._hook_time += time.perf_counter() - t0
        if (
            loss is not None
            and isinstance(loss, torch.Tensor)
            and not torch.isfinite(loss).all()
            and not self._seen_nonfinite
        ):
            self._seen_nonfinite = True
            if self.verbose:
                print(f"[neuralsurgeon] step {step}: loss is not finite")
            self._dump_blackbox(step, "loss")
            if self.halt_on_nonfinite:
                raise NonFiniteError(f"loss is not finite at step {step}")
        if partial:
            return
        if explicit:
            said = not self._amp_skipping  # by the caller; a scaler's update() does not say that much
            self._iteration = {
                "complete": True,
                "sure": said,
                "after": [],
                "grads": said or not self._passes_beyond,
            }
            self._held = self._held_grads() if len(self.optimizers) > 1 and self._on_schedule(step) else None
            self._after_step(step)
        else:
            self._open_window(step)

    def _after_step(self, step: int) -> None:
        """Between two iterations: snapshot, watch, interventions, and the reasons to stop."""
        self._in_after_step = True
        try:
            self._between_steps(step)
        except _MaxStepsReached:
            self._cut = not self._running_late  # late: the loop has begun the next iteration
            raise
        finally:
            self._in_after_step = False

    def _between_steps(self, step: int) -> None:
        if self.snapshot_every and step % self.snapshot_every == 0:
            self._try_snapshot(step)
        if self.watch is not None and step > 0 and step % self.watch["every"] == 0:
            self._watch_check(step)
        if self.surgeon is not None:
            self.surgeon.boundary(self.step_idx)
            if self.surgeon.stop_requested and self.stop_raises:
                if not (self.snapshot_every and step % self.snapshot_every == 0):
                    self._try_snapshot(step)
                if self.verbose:
                    print(f"[neuralsurgeon] stopped by request after step {step}")
                raise StopTraining(f"stopped by request after step {step}")
        if self.max_steps is not None and self.step_idx >= self.max_steps:
            raise _MaxStepsReached()

    def _check_nonfinite(self, step: int, ids: list[int], vals: np.ndarray) -> None:
        if self._seen_nonfinite or self._amp_skipping:  # the scaler found inf/NaN gradients: expected
            return
        bad = np.nonzero(vals[:, S.IDX["frac_nonfinite"]] > 0)[0]
        if len(bad) == 0:
            return
        self._seen_nonfinite = True
        from .analysis import execution_rank

        infos = [self._tensor_info[ids[i]] for i in bad]
        loss = self._scalars_pending.get("loss")
        if loss is None and self._bwd_loss is not None:
            loss = self._bwd_loss[0]
        if isinstance(loss, torch.Tensor) and not bool(torch.isfinite(loss).all()):
            infos.append({"name": "loss", "kind": "loss", "order": 0})
        infos.sort(key=lambda t: execution_rank(t["kind"], t["order"]))
        o = infos[0]
        where = "loss" if o["kind"] == "loss" else f"{o['kind']} of {o['name']}"
        assert self._writer is not None
        self._writer.add_event(step, "nonfinite", tensor=o["name"], kind=o["kind"], count_tensors=len(infos))
        self._dump_blackbox(step, where)
        if self.verbose:
            print(f"[neuralsurgeon] step {step}: NaN/Inf first appears in {where} ({len(infos)} tensors affected)")
        if self.halt_on_nonfinite:
            raise NonFiniteError(f"non-finite values at step {step} in {o['kind']} of {o['name']}")

    # Loss capture: most loops compute the loss outside the model, so the
    # tensor that .backward() is called on is taken as the loss (averaged over
    # micro-batches) unless the user logs one with ns.log(loss=...).
    def _patch_backward(self) -> None:
        global _ORIG_BACKWARD, _PATCH_USERS
        self._bwd_loss = None
        self._start_stack = _thread_stack()
        with _PATCH_LOCK:
            if _PATCH_USERS == 0:
                _ORIG_BACKWARD = torch.Tensor.backward
                torch.Tensor.backward = _backward  # type: ignore[method-assign,assignment]
            _PATCH_USERS += 1

    def _unpatch_backward(self) -> None:
        global _ORIG_BACKWARD, _PATCH_USERS
        # count, not a look at _OPEN: two threads closing at once would each
        # see the other still open and neither would restore backward
        with _PATCH_LOCK:
            _PATCH_USERS -= 1
            if _PATCH_USERS == 0 and _ORIG_BACKWARD is not None:
                if torch.Tensor.backward is _backward:
                    torch.Tensor.backward = _ORIG_BACKWARD  # type: ignore[method-assign]
                _ORIG_BACKWARD = None

    def _count_backward(self) -> None:
        self._backward_seen = self._went_on = True
        self._passes += 1
        if self._window is not None:
            n = len(self._window)
            self._backwards = (self._backwards[0] if self._backwards else n, n)
            if self._passes == 1 and len(self.optimizers) > 1:
                self._note_left()

    def _record_backward(self, tensor: torch.Tensor) -> None:
        if self._loss_kind is None and tensor.grad_fn is not None and self.step_idx < 5:
            self._loss_kind = _loss_kind(tensor)
        v = tensor.detach().float().reshape(())
        for sc in self._scalers:
            # under a GradScaler, backward() gets scaler.scale(loss): record the loss itself
            scale = getattr(sc, "_scale", None)
            if isinstance(scale, torch.Tensor) and sc.is_enabled():
                v = v / scale.to(v.device).reshape(())
            break
        acc = self._bwd_loss
        self._bwd_loss = (v, 1) if acc is None else (acc[0] + v, acc[1] + 1)

    def _measuring_memory(self) -> bool:
        m = self.memory_every
        return bool(m) and (self.step_idx == 1 or (self.step_idx > 1 and self.step_idx % m == 0))

    def _mem_start(self, args, kwargs) -> None:
        from .memory import SavedTensorMeter, param_storage_keys

        if self._mem_meter is not None:  # a forward that raised never reached its end hook
            self._mem_meter.__exit__(None, None, None)
            self._mem_meter = None
        if not torch.is_grad_enabled() or not self._measuring_memory():
            return
        top = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
        # Older torch can't tell whether the user has hooks of their own: don't risk
        # switching them off (CPU offload, say) to measure.
        if top is None or top(False) is not None:
            # the user has saved-tensor hooks of their own (CPU offload, ...): only the
            # innermost apply, so measuring would switch theirs off for this step
            self._mem_pending["activations_unknown"] = 1
            return
        x = _first_tensor(args) if args else None
        if x is None and kwargs:
            x = _first_tensor(kwargs)
        if x is not None and x.dim() >= 1:
            self._mem_pending["batch"] = max(self._mem_pending.get("batch", 0), int(x.shape[0]))
        if "peak" not in self._mem_pending and any(p.is_cuda for p in self.model.parameters()):
            dev = next(p.device for p in self.model.parameters() if p.is_cuda)
            torch.cuda.reset_peak_memory_stats(dev)
            self._mem_pending["peak"] = dev  # read after the optimizer step
        self._mem_meter = SavedTensorMeter(param_storage_keys(self.model)).__enter__()

    def _mem_end(self) -> None:
        m = self._mem_meter
        if m is None:
            return
        m.__exit__(None, None, None)
        self._mem_meter = None
        # micro-batches free their saved tensors in backward: the peak is the largest one
        self._mem_pending["activations"] = max(self._mem_pending.get("activations", 0), m.bytes)

    def _mem_finish(self) -> None:
        """After the primary optimizer step of a measuring step."""
        from .memory import static_bytes

        if not self._mem_pending:
            return
        pend, self._mem_pending = self._mem_pending, {}
        vals = static_bytes(self.model, self.optimizers)
        vals.update({k: v for k, v in pend.items() if k in ("batch", "activations")})
        if pend.get("activations_unknown"):
            vals.pop("activations", None)
        dev = pend.get("peak")
        if isinstance(dev, torch.device):
            vals["peak"] = torch.cuda.max_memory_allocated(dev)
            vals["device_total"] = torch.cuda.get_device_properties(dev).total_memory
        for k, v in vals.items():
            self._scalars_pending[f"mem/{k}"] = float(v)

    def _root_pre_hook(self, module, args, kwargs):
        if "torch._dynamo" in sys.modules:  # a compile may have just happened
            _restore_step_hooks(self.optimizers)
        if module.training and torch.is_grad_enabled():
            self._went_on = True
        if self.memory_every:
            self._mem_start(args, kwargs)
        if self.blackbox_steps:
            # References, not copies (a copy per step would cost memory traffic on every
            # step). Version counters tell, at dump time, whether a tensor was modified
            # in place after the forward pass (reused input buffers).
            self._blackbox.append((self.step_idx, args, kwargs, _versions((args, kwargs))))
        if kwargs and isinstance(kwargs.get("labels"), torch.Tensor):
            self.log_labels(kwargs["labels"], kwargs.get("input_ids"))
        if "act" not in self.capture or not self._recording():
            return None
        x = _first_tensor(args) if args else None
        if x is None and kwargs:
            x = _first_tensor(kwargs)
        if x is not None:
            t0 = time.perf_counter()
            tid = self._tid("<input>", "act", "<input>", "input", x.shape, x.dtype)
            self._accumulate(tid, self._raw(x), x.numel())
            self._hook_time += time.perf_counter() - t0
        return None

    def _dump_blackbox(self, step: int, where: str) -> None:
        """Write the inputs of the last few steps (the bad one included)."""
        if not self.blackbox_steps or not self._blackbox or self._writer is None:
            return
        try:

            def cpu(o):
                if isinstance(o, torch.Tensor):
                    return o.detach().cpu()
                if isinstance(o, (list, tuple)):
                    return [cpu(x) for x in o] if not isinstance(o, tuple) else tuple(cpu(x) for x in o)
                if isinstance(o, dict):
                    return {str(k): cpu(v) for k, v in o.items()}
                if o is None or isinstance(o, (bool, int, float, str)):
                    return o
                return f"<{type(o).__name__}: not saved> {repr(o)[:200]}"  # keep the file safely loadable

            d = self.path / "blackbox"
            d.mkdir(exist_ok=True)
            f = d / f"nonfinite-step-{step:07d}.pt"
            atomic_save(
                {
                    "step": step,
                    "where": where,
                    "batches": [
                        {"step": s, "args": cpu(a), "kwargs": cpu(k), "modified_after_capture": _versions((a, k)) != v}
                        for s, a, k, v in self._blackbox
                    ],
                    "snapshot": str(self._snapshots[-1].name) if self._snapshots else None,
                },
                f,
            )
            self._writer.add_event(step, "blackbox", file=f"blackbox/{f.name}", steps=[s for s, *_ in self._blackbox])
            if self.verbose:
                print(f"[neuralsurgeon] black box: inputs of steps {[s for s, *_ in self._blackbox]} saved to {f}")
        except Exception as e:  # never break training for the black box
            if self.verbose:
                print(f"[neuralsurgeon] could not write black box: {e!r}")

    def _try_snapshot(self, step: int) -> bool:
        """`save_snapshot`, but a snapshot that can't be written doesn't end the training."""
        try:
            self.save_snapshot(step)
        except Exception as e:  # OSError, or RuntimeError from torch.save
            self._snapshot_failed(step, e)
            return False
        return True

    def _snapshot_failed(self, step: int, e: Exception) -> None:
        print(f"[neuralsurgeon] could not write the snapshot of step {step}: {e!r}")
        if not self._frozen_base_written:
            self._frozen_seen.clear()  # nothing on the disk to refer to: write the base again next time
        if self._writer is not None:
            self._writer.add_event(step, "snapshot_failed", error=repr(e))

    def save_snapshot(self, step: int | None = None) -> Path:
        """Save model + optimizer + RNG state, for resuming or replaying from here."""
        step = self.step_idx if step is None else step
        d = self.path / "snapshots"
        d.mkdir(exist_ok=True)
        f = d / f"step-{step:07d}.pt"
        model_state, frozen_ref = self._snapshot_model_state(d)
        early = self._early if self._running_late else None
        if early is not None:
            model_state.update({k: v for k, v in early["model"].items() if k in model_state})
        several = len(self.optimizers) > 1
        side = d / f"state-{step:07d}.pt"
        automatic = self._in_after_step or self._running_late
        state: dict[str, Any] = {
            "step": step,
            "model": model_state,
            "optimizers": [o.state_dict() for o in self.optimizers],
            "optimizer_params": [
                [self._param_name.get(id(p), "?") for g in o.param_groups for p in g["params"]] for o in self.optimizers
            ],
            "rng": early["rng"] if early is not None else capture_rng_state(),
        }
        if several:  # the state sidecar has the last word
            if not automatic:  # by hand: the moment is the caller's, and the passes until now came before it
                self._passes, self._held, self._left_now = 0, None, {}
            state["iteration"], state["grads"] = self._so_far(), self._left_so_far()
            if self._window is not None and not state["grads"].keys() <= self._left.keys():
                state["iteration"]["grads"] = False  # no iteration has ended yet: they may be cleared
        if frozen_ref is not None:
            state["frozen_base"] = frozen_ref
        if self._pending_extra is not None and self._pending_extra[0] == step:
            self._pending_extra = None  # it belongs to the snapshot that this one replaces, as does the file
        with contextlib.suppress(OSError):
            side.unlink()
        atomic_save(state, f)
        # Schedulers and AMP scalers are usually stepped right *after*
        # optimizer.step(), which is where this runs. Their state is written
        # just before the next optimizer step (or at close) instead.
        self._flush_extra_state()
        if self.extra_state or several:
            self._pending_extra = (step, side)
        self._snapped = (step, len(self._window or ()), automatic)
        again = f in self._snapshots
        if again:
            self._snapshots.remove(f)
        self._snapshots.append(f)
        while len(self._snapshots) > self.keep_snapshots:
            old = self._snapshots.pop(0)
            with contextlib.suppress(OSError):
                old.unlink()
                old.with_name(old.name.replace("step-", "state-")).unlink()
        if self._writer is not None and not again:
            self._writer.add_event(step, "snapshot", file=f"snapshots/{f.name}")
        return f

    def _snapshot_model_state(self, d: Path) -> tuple[dict, dict | None]:
        """The model state to put in a snapshot, and its reference to the frozen base.

        Frozen parameters are written once to ``frozen-base.pt`` with a SHA-256
        per tensor. Later snapshots refer to them by digest. A frozen tensor is
        rehashed only when its storage or version counter changed, and stored in the
        snapshot itself if its content no longer matches the base."""
        sd = self.model.state_dict()
        if self.snapshot_frozen != "once":
            return sd, None
        frozen = {p.data_ptr(): p for p in self.model.parameters() if not p.requires_grad and p.numel()}
        if not frozen:
            return sd, None
        keep: dict = {}
        refs: dict[str, str] = {}
        new_base: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            p = frozen.get(v.data_ptr()) if isinstance(v, torch.Tensor) and v.numel() else None
            if p is None:
                keep[k] = v
                continue
            seen = self._frozen_seen.get(k)
            if seen is not None and seen[:2] == (p.data_ptr(), p._version):
                refs[k] = seen[2]
                continue
            digest = tensor_digest(v)
            if seen is not None and seen[2] == digest:
                self._frozen_seen[k] = (p.data_ptr(), p._version, digest)
                refs[k] = digest
            elif not self._frozen_base_written:
                new_base[k] = v
                self._frozen_seen[k] = (p.data_ptr(), p._version, digest)
                refs[k] = digest
            else:
                keep[k] = v  # changed since the base was written, or frozen later: kept in full
        if new_base:
            digests = {k: refs[k] for k in new_base}
            if (d / FROZEN_BASE).exists():  # a resumed run: never change what older snapshots refer to
                old = safe_load(d / FROZEN_BASE)
                for k in [k for k in new_base if k in old["digests"] and old["digests"][k] != digests[k]]:
                    keep[k] = new_base.pop(k)
                    refs.pop(k)
                    self._frozen_seen.pop(k)
                new_base = {**old["tensors"], **new_base}
                digests = {**old["digests"], **{k: digests[k] for k in new_base if k in digests}}
            atomic_save({"format": 1, "tensors": new_base, "digests": digests}, d / FROZEN_BASE)
        self._frozen_base_written = True
        return keep, ({"file": FROZEN_BASE, "digests": refs} if refs else None)

    def _unfinished(self, exc: BaseException | None) -> dict:
        """What the loop had not yet done with the objects in ``state=`` when the run ended.

        ``missing``: scheduler steps, by name, where the scheduler made the same number of them
        after every optimizer step so far, and the run was cut short before those of the last.
        ``unknown``: names of objects that the loop may have been about to change. After a normal
        end that is only a scheduler that always stepped, but not after the last optimizer step:
        a `break` before scheduler.step(), or a warm-up that was over. After an error in what looks
        like the next iteration, it is also a scheduler that has not stepped yet within the first two
        iterations, and a gradient scaler whose update() is missing."""
        early = self._cut or (exc is not None and not self._went_on)
        missing: dict[str, int] = {}
        unknown: list[str] = []
        for k, t in self._turns.items():
            n = t.missing()
            if n and early:
                missing[k] = n
            elif n:
                unknown.append(k)
            elif n is None:
                if t.obj in self._scalers:
                    used = self._scaler_used or self.step_idx - self.start_step <= 2
                    in_doubt = not self._scaler_updated and (early or (exc is not None and used))
                else:
                    in_doubt = early or (exc is not None and t.too_new())
                if in_doubt:
                    unknown.append(k)
        return {**({"missing": missing} if missing else {}), **({"unknown": unknown} if unknown else {})}

    def _flush_extra_state(self, unfinished: dict | None = None) -> None:
        pending = self._pending_extra
        if pending is None:
            return
        self._pending_extra = None
        step, f = pending
        if f.with_name(f.name.replace("state-", "step-")).exists():
            try:
                several: dict = {}
                if len(self.optimizers) > 1 and self._window is None:  # else the snapshot itself knows as much
                    several = {"iteration": self._iteration, "grads": self._held or {}}
                atomic_save(
                    {
                        "step": step,
                        **several,
                        **({"unfinished": unfinished} if unfinished else {}),
                        "state": {k: _loadable_state(o) for k, o in self.extra_state.items()},
                        # what the schedulers wrote into the optimizers (lr, momentum, ...) after the snapshot
                        "param_groups": [
                            [{k: v for k, v in g.items() if k != "params"} for g in o.param_groups]
                            for o in self.optimizers
                        ],
                    },
                    f,
                )
            except Exception as e:  # as in _try_snapshot
                self._snapshot_failed(step, e)

    def _finalize_tensor_order(self) -> None:
        for info in self._tensor_info:
            mod = info["module"]
            if mod in self._fwd_order:
                info["order"] = self._fwd_order[mod]
            else:
                # parameter of a non-leaf module: place it at its first child's position
                cands = [o for n, o in self._fwd_order.items() if n.startswith(mod + ".")] if mod else []
                info["order"] = min(cands) if cands else 10**6


def _backward(tensor, *args, **kwargs):
    """Tensor.backward while sessions are open: note scalar losses."""
    s = current()
    if s is not None and not s._closed:
        s._count_backward()
        if tensor.numel() == 1 and tensor.is_floating_point():
            s._record_backward(tensor)
    return _ORIG_BACKWARD(tensor, *args, **kwargs)


def _versions(o) -> tuple:
    out = []

    def walk(x):
        if isinstance(x, torch.Tensor):
            try:
                out.append(x._version)
            except RuntimeError:  # inference tensors have no version counter
                out.append(-1)
        elif isinstance(x, (list, tuple)):
            for y in x:
                walk(y)
        elif isinstance(x, dict):
            for y in x.values():
                walk(y)

    walk(o)
    return tuple(out)


def _watch_config(watch: dict | None) -> dict | None:
    """Validate ``inspect(watch=...)``: run the detectors every ``every`` steps
    while training and, with ``pause``, wait at the step boundary for an agent
    or a person to look when a new finding at ``severity`` or above appears."""
    if watch is None:
        return None
    allowed = {"every", "severity", "pause", "timeout", "on_timeout", "detectors"}
    extra = set(watch) - allowed
    if extra:
        raise ValueError(f"unknown watch options: {sorted(extra)}; allowed: {sorted(allowed)}")
    cfg = {
        "every": int(watch.get("every", 10)),
        "severity": watch.get("severity", "error"),
        "pause": bool(watch.get("pause", True)),
        "timeout": float(watch.get("timeout", 600.0)),
        "on_timeout": watch.get("on_timeout", "continue"),
        "detectors": set(watch.get("detectors") or ()),
    }
    if cfg["every"] < 1:
        raise ValueError("watch every must be >= 1")
    if cfg["severity"] not in ("info", "warning", "error"):
        raise ValueError('watch severity must be "info", "warning" or "error"')
    if cfg["on_timeout"] not in ("continue", "stop"):
        raise ValueError('watch on_timeout must be "continue" or "stop"')
    if cfg["timeout"] <= 0:
        raise ValueError("watch timeout must be > 0 seconds")
    return cfg


class _MaxStepsReached(Exception):
    pass


class StopTraining(_MaxStepsReached):
    """Raised at a step boundary after a ``stop`` command; ``inspect()`` swallows it."""


@contextlib.contextmanager
def inspect(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | Iterable[torch.optim.Optimizer] | None = None,
    **kwargs: Any,
) -> Iterator[Session]:
    """Record a training (or inference) run of ``model``.

    Example::

        from neuralsurgeon import inspect

        with inspect(model, optimizer=opt):
            train(model, dataset)

    Steps are detected from ``optimizer.step()``. Without an optimizer
    argument, any optimizer that owns the model's parameters is picked up.
    For loops with no optimizer, call ``session.step()`` yourself.
    """
    s = Session(model, optimizer, **kwargs).start()
    exc: BaseException | None = None
    try:
        yield s
    except _MaxStepsReached:
        pass
    except BaseException as e:
        exc = e
        raise
    finally:
        s.close(exc)


def _scalars_to_host(pending: dict[str, Any]) -> dict[str, float]:
    """Scalar values as floats, with one device->host copy per device instead of one per value."""
    out: dict[str, float] = {}
    # grouped by device and kind: integers stay int64 (exact), floats go as
    # float64, or float32 on MPS, which has no float64
    by_dev: dict[Any, list[tuple[str, torch.Tensor]]] = {}
    for k, v in pending.items():
        if isinstance(v, torch.Tensor) and v.numel() == 1:
            kind = v.is_floating_point() or v.is_complex()
            by_dev.setdefault((v.device, kind), []).append((k, v))
        else:
            out[k] = float(v.float().cpu()) if isinstance(v, torch.Tensor) else float(v)
    for (dev, is_float), items in by_dev.items():
        if is_float:
            dt = torch.float32 if dev.type == "mps" else torch.float64
        else:
            dt = torch.int64
        host = (
            torch.stack(
                [
                    v.detach().reshape(()).real.to(dt) if v.is_complex() else v.detach().reshape(()).to(dt)
                    for _, v in items
                ]
            )
            .cpu()
            .tolist()
        )
        out.update({k: float(x) for (k, _), x in zip(items, host)})
    return {k: out[k] for k in pending}  # keep the caller's order


def _is_grad_scaler(obj: Any) -> bool:
    return type(obj).__name__ == "GradScaler" and callable(getattr(obj, "update", None)) and hasattr(obj, "get_scale")


def _any_nonzero(t: torch.Tensor) -> bool:
    v = t.detach()
    return bool((v.coalesce().values() if v.is_sparse else v).any())


class _Turns:
    """How often a scheduler steps between two steps of the optimizer."""

    def __init__(self, obj: Any):
        self.obj = obj
        self.start = self._count()
        self.at: int | None = None  # its count right after the latest optimizer step
        self.every: int | None = None  # its steps after each optimizer step; None: they vary
        self.seen = 0
        self.first = True

    def _count(self) -> int | None:
        obj = self.obj
        if not hasattr(obj, "optimizer") and getattr(obj, "_schedulers", None):
            obj = obj._schedulers[0]  # ChainedScheduler in some versions of torch
        n = getattr(obj, "last_epoch", None)
        if n is None and getattr(obj, "_schedulers", None):
            n = getattr(obj._schedulers[0], "last_epoch", None)
        return n if isinstance(n, int) else None

    def before_step(self) -> None:
        n = self._count()
        if self.first:
            self.first = False
            if n != self.start:  # it steps before the optimizer, or by a rule of its own
                self.start = None
        if self.at is None or n is None:
            return
        steps = n - self.at
        self.every = steps if self.seen == 0 or steps == self.every else None
        self.seen += 1
        self.at = None

    def after_step(self) -> None:
        self.at = self._count()

    def too_new(self) -> bool:
        """It is a scheduler, and there were too few iterations to know when it steps."""
        return self.seen < 2 and self.at is not None

    def missing(self) -> int | None:
        """Steps still to come after the latest optimizer step, None if nothing tells."""
        n = self._count()
        if n is None or self.at is None:
            return None
        if self.start is None:
            return None
        if self.seen >= 2 and self.every:
            return max(self.every - (n - self.at), 0)
        return 0 if n > self.at else None


class _ScalerHandle:
    """Removes a method wrapper again (a hook-handle lookalike for Session._handles)."""

    def __init__(self, scaler: Any, name: str, wrapper: Any):
        self.scaler, self.name, self.wrapper = scaler, name, wrapper
        setattr(scaler, name, wrapper)

    def remove(self) -> None:
        if self.scaler.__dict__.get(self.name) is self.wrapper:
            delattr(self.scaler, self.name)


def _wrap_scaler(scaler: Any, session: Session) -> list[_ScalerHandle]:
    """Follow ``scaler.step(optimizer)`` and ``scaler.update()``."""
    orig_step, orig_update = scaler.step, scaler.update
    ref = weakref.ref(session)

    def step(optimizer: Any, *args: Any, **kwargs: Any) -> Any:
        s = ref()
        if s is None:
            return orig_step(optimizer, *args, **kwargs)
        return s._around_scaler_step(optimizer, lambda: orig_step(optimizer, *args, **kwargs))

    def update(*args: Any, **kwargs: Any) -> Any:
        out = orig_update(*args, **kwargs)
        s = ref()
        if s is not None:
            s._after_scaler_update(scaler)
        return out

    return [_ScalerHandle(scaler, "step", step), _ScalerHandle(scaler, "update", update)]


def log_labels(labels: torch.Tensor, input_ids: torch.Tensor | None = None, ignore_index: int = -100) -> None:
    """Record target-label statistics in the active session (see `Session.log_labels`)."""
    s = current()
    if s is not None:
        s.log_labels(labels, input_ids, ignore_index)


def log(**values: float | torch.Tensor) -> None:
    """Log scalars into the active session (no-op when none is active).

    Call it before ``optimizer.step()``, which ends the step: see `Session.log`."""
    s = current()
    if s is not None:
        s.log(**values)


def step() -> None:
    """End a step of the active session manually."""
    s = current()
    if s is not None:
        s.step()
