"""Time travel: replay steps from snapshots, bisect to the first bad step, and
re-run a stretch of training with a change ("what if the LR had been lower?").

Replaying needs two things from you, because NeuralSurgeon can't know how your
loop gets its data:

    def train_step(model, optimizer, batch):    # one optimizer step, returns the loss
        x, y = batch
        loss = F.cross_entropy(model(x), y)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        return loss

    def batch_at(step):                         # the batch step `step` used (0-based)
        return dataset[step * bs:(step + 1) * bs]

    rp = ns.Replay("runs/my-run", model, opt, train_step, batch_at)
    bad = rp.bisect()                           # first step where weights/loss go non-finite
    trace = rp.run(bad.step, bad.step, hist_every=1)              # full detail of that step
    fix = rp.run(bad.step - 50, bad.step + 50, changes={"lr": 1e-4})  # counterfactual

Snapshots are opt-in: they come from ``inspect(..., snapshot_every=N)``. Steps
are 0-based (the first ``optimizer.step()`` is step 0). A snapshot at step k
holds the state *after* step k, including RNG state, so replaying steps
k+1, k+2, ... reproduces the original run exactly as long as ``batch_at`` is
deterministic (or draws from the restored RNG in the same order as the loop).
Runs recorded through the Lightning or Hugging Face integrations cannot be
replayed: the Trainer owns the loop. See examples/replay.py.
"""

from __future__ import annotations

import contextlib
import functools
import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .recorder import Session
from .store import Run

TrainStep = Callable[[nn.Module, Any, Any], Any]
BadFn = Callable[[nn.Module, Any, "float | None"], bool]


def default_is_bad(model: nn.Module, optimizers, loss: float | None) -> bool:
    """Non-finite loss or any non-finite parameter."""
    if loss is not None and not math.isfinite(loss):
        return True
    with torch.no_grad():
        return any(not bool(torch.isfinite(p).all()) for p in model.parameters())


class ReplayMismatchError(RuntimeError):
    """Replaying a recorded step gave a different loss than the recording:
    ``batch_at`` or ``train_step`` does not reproduce the original run."""


@dataclass
class ReplayResult:
    start: int
    stop: int
    losses: dict[int, float]
    run: Run | None = None
    changes: dict = field(default_factory=dict)
    went_bad_at: int | None = None

    def __repr__(self) -> str:
        bad = f", went bad at {self.went_bad_at}" if self.went_bad_at is not None else ""
        where = f", recorded at {self.run.path}" if self.run is not None else ""
        return f"ReplayResult(steps {self.start}..{self.stop}{bad}{where})"


@dataclass
class BisectResult:
    step: int | None  # first bad step, None if not reproduced in the searched interval
    last_good_snapshot: int | None
    snapshots_checked: int
    steps_replayed: int
    first_bad_snapshot: int | None = None
    interval: tuple[int, int] | None = None  # steps replayed one by one
    reproduced: bool = False
    monotone: bool | None = None  # False: a later snapshot was healthy again (transient failure)
    notes: list[str] = field(default_factory=list)

    def __repr__(self) -> str:
        if self.step is None:
            return (
                f"BisectResult(not reproduced in steps {self.interval}; {self.steps_replayed} steps "
                f"replayed{'; ' + ' '.join(self.notes) if self.notes else ''})"
            )
        return (
            f"BisectResult(first bad step {self.step}; replayed {self.steps_replayed} steps from "
            f"snapshot {self.last_good_snapshot}, checked {self.snapshots_checked} snapshots"
            + ("; NOT monotone: the failure is transient" if self.monotone is False else "")
            + ")"
        )


@dataclass
class VerifyResult:
    """How a replay compares with the recorded run."""

    status: str  # exact | within_tolerance | diverged | no_reference (nothing was compared)
    start: int
    stop: int
    compared: int
    first_mismatch: int | None = None
    max_abs_diff: float = 0.0
    recorded: dict[int, float] = field(default_factory=dict)
    replayed: dict[int, float] = field(default_factory=dict)

    def __repr__(self) -> str:
        extra = f", first mismatch at step {self.first_mismatch}" if self.first_mismatch is not None else ""
        return (
            f"VerifyResult({self.status}: {self.compared} losses compared over steps "
            f"{self.start}..{self.stop}, max |diff| {self.max_abs_diff:.3g}{extra})"
        )


def _loss_value(out) -> float | None:
    if out is None:
        return None
    if isinstance(out, torch.Tensor):
        return float(out.detach().float().mean())
    if isinstance(out, (int, float)):
        return float(out)
    loss = getattr(out, "loss", None)
    if loss is None and isinstance(out, dict):
        loss = out.get("loss")
    return _loss_value(loss) if loss is not None else None


class Replay:
    """Re-run a recorded training run from its snapshots.

    `model` and `optimizers` are fresh instances of the ones recorded;
    `train_step(model, optimizer, batch)` performs one optimizer step, and
    `batch_at(step)` returns the batch that step used. Snapshots are loaded
    with PyTorch's weights-only loader unless `trust=True`.
    """

    def __init__(
        self,
        run: str | Path | Run,
        model: nn.Module,
        optimizers: torch.optim.Optimizer | Iterable[torch.optim.Optimizer],
        train_step: TrainStep,
        batch_at: Callable[[int], Any],
        *,
        state: dict | None = None,
        trust: bool = False,
    ):
        self.source = run if isinstance(run, Run) else Run(run)
        self.model = model
        self.optimizers = [optimizers] if isinstance(optimizers, torch.optim.Optimizer) else list(optimizers)
        self.train_step = train_step
        self.batch_at = batch_at
        self.state = dict(state or {})  # schedulers, scalers... restored with each snapshot
        self.trust = trust
        self.snapshots = self.source.snapshots()
        if not self.snapshots:
            raise FileNotFoundError(
                f"{self.source.path} has no snapshots: record with inspect(..., snapshot_every=N) to enable replay"
            )

    # ------------------------------------------------------------------ core
    def _opt_arg(self):
        return self.optimizers[0] if len(self.optimizers) == 1 else self.optimizers

    def restore(self, before: int) -> int:
        """Load the latest snapshot taken before step `before`; return its step."""
        cands = [s for s in self.snapshots if s < before]
        if not cands:
            raise ValueError(f"no snapshot before step {before} (snapshots: {self.snapshots})")
        snap = self.source.load_snapshot(
            cands[-1], model=self.model, optimizers=self.optimizers, state=self.state, trust=self.trust
        )
        return int(snap["step"])  # an older one when the newest has no scheduler state

    def _step(self, step: int) -> float | None:
        return _loss_value(self.train_step(self.model, self._opt_arg(), self.batch_at(step)))

    def run_steps(
        self,
        start: int,
        stop: int,
        *,
        changes: dict | Callable | None = None,
        record: bool = True,
        name: str | None = None,
        is_bad: BadFn | None = None,
        stop_when_bad: bool = True,
        **inspect_kwargs,
    ) -> ReplayResult:
        """Replay steps start..stop (inclusive). Steps between the snapshot and
        `start` are fast-forwarded without recording. Surgery done during the
        original run is applied again at the same steps."""
        snap = self.restore(start)
        rec: Session | None = None
        events = self._surgery_events()
        surgeon = None
        if events:
            from .surgery import Surgeon

            surgeon = Surgeon(self.model, self.optimizers, state=self.state).attach()
            # Interventions made before the snapshot: their effect on weights, optimizer settings
            # and schedulers is in the snapshot; only their hooks need re-installing. The sidecar is
            # written after the boundary that follows the snapshot, so its schedulers know that one too.
            past = [ev for st, ev in events if st <= snap and ev.get("op") != "reinit_apply"]
            sidecar = (self.source.path / "snapshots" / f"state-{snap:07d}.pt").exists()
            at_once = [e for e in events if sidecar and e[0] == snap + 1 and e[1].get("op") != "reinit_apply"]
            events = [e for e in events if e[0] > snap and e not in at_once]
            with self._schedulers_kept():
                kept = [
                    (g, {k: v for k, v in g.items() if k != "params"}) for o in self.optimizers for g in o.param_groups
                ]
                for ev in past:
                    surgeon.replay_event(ev)
                for g, values in kept:
                    g.update(values)
                for _, ev in at_once:
                    surgeon.replay_event(ev)

        def step(s: int) -> float | None:
            if surgeon is not None:
                surgeon.step = s
                for st, ev in events:
                    if st == s:
                        surgeon.replay_event(ev)
                        if rec is not None:
                            rec.emit_event(
                                s,
                                "surgery",
                                replayed=True,
                                **{k: v for k, v in ev.items() if k not in ("step", "type", "time")},
                            )
            return self._step(s)

        undo: list = []
        losses: dict[int, float] = {}
        went_bad = None
        try:
            for s in range(snap + 1, start):
                step(s)
            undo = _apply_changes(self.model, self.optimizers, changes, self.state)
            if record:
                kw: dict[str, Any] = dict(
                    hist_every=1, weight_every=1, update_every=1, verbose=False, exact_nonfinite=True, control=False
                )
                kw.update(inspect_kwargs)
                label = name or f"replay-{start}-{stop}" + _slug_changes(changes)
                rec = Session(
                    self.model,
                    self.optimizers,
                    run=label,
                    runs_dir=self.source.path / "replays",
                    start_step=start,
                    meta={
                        "parent": self.source.name,
                        "replay": {"start": start, "stop": stop, "from_snapshot": snap, "changes": _describe(changes)},
                    },
                    **kw,
                ).start()
            exc = None
            try:
                for s in range(start, stop + 1):
                    loss = step(s)
                    if loss is not None:
                        losses[s] = loss
                    if is_bad is not None and is_bad(self.model, self._opt_arg(), loss):
                        went_bad = s
                        if stop_when_bad:
                            break
            except BaseException as e:
                exc = e
                raise
            finally:
                if rec is not None:
                    rec.close(exc)
        finally:
            for u in undo:
                u()
            if surgeon is not None:
                surgeon.close()
        return ReplayResult(
            start, stop, losses, Run(rec.path) if rec is not None else None, _describe(changes), went_bad
        )

    @contextlib.contextmanager
    def _schedulers_kept(self) -> Iterator[None]:
        """Interventions replayed inside leave the restored schedulers as they are.

        They start from the base rates the run began with, so that a later ``undo`` finds
        the same earlier values as in the original run."""
        scheds = [s for s in self.state.values() if hasattr(s, "base_lrs") and hasattr(s, "optimizer")]
        bases = [list(s.base_lrs) for s in scheds]
        for s in scheds:
            s.base_lrs = [g.get("initial_lr", b) for g, b in zip(s.optimizer.param_groups, s.base_lrs)]
        try:
            yield
        finally:
            for s, b in zip(scheds, bases):
                s.base_lrs[:] = b

    def _surgery_events(self) -> list[tuple[int, dict]]:
        return [
            (int(e["step"]), e)
            for e in self.source.events
            if e.get("type") == "surgery" and e.get("ok") and not e.get("replayed")
        ]

    # alias that reads well: rp.run(100, 120)
    run = run_steps

    def bisect(
        self,
        is_bad: BadFn = default_is_bad,
        *,
        until: int | None = None,
        record: bool = True,
        strategy: str = "binary",
        precheck: bool = True,
    ) -> BisectResult:
        """Find the first step after which `is_bad(model, optimizer, loss)` holds.

        Snapshots are checked with ``loss=None`` (by binary search, or one by
        one with ``strategy="linear"``); then the steps after the last good
        snapshot are replayed one at a time, and the replay of the bad step is
        recorded in full detail.

        Binary search assumes that once the state is bad it stays bad (true for
        NaN/Inf weights). The result says whether that held for the last
        snapshot (``monotone``) and whether the failure reproduced at all
        (``reproduced``): nondeterministic kernels or a ``batch_at`` that does
        not return the original batches can make it vanish on replay. A
        predicate that returns None for ``loss=None`` (it needs a loss to
        decide) makes bisect replay from the earliest snapshot instead.

        Before replaying, bisect replays the first step after the last good
        snapshot and compares its loss with the recording (``precheck``);
        if they differ by more than 0.1%, ``batch_at`` or ``train_step`` does
        not reproduce the run, and it raises `ReplayMismatchError` rather
        than search with the wrong data.
        """
        snaps = self.snapshots
        checked = 0
        notes: list[str] = []

        def check(i):
            nonlocal checked
            self.source.load_snapshot(
                snaps[i], model=self.model, optimizers=self.optimizers, state=self.state, trust=self.trust
            )
            checked += 1
            return is_bad(self.model, self._opt_arg(), None)

        first_bad = None
        unknown = False
        if strategy == "linear":
            for i in range(len(snaps)):
                v = check(i)
                if v is None:
                    unknown = True
                    break
                if v:
                    first_bad = i
                    break
        elif strategy == "binary":
            lo, hi = 0, len(snaps) - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                v = check(mid)
                if v is None:
                    unknown = True
                    break
                if v:
                    first_bad, hi = mid, mid - 1
                else:
                    lo = mid + 1
        else:
            raise ValueError("strategy must be 'binary' or 'linear'")

        end_default = until if until is not None else self.source.num_steps - 1
        if unknown:
            notes.append(
                "the predicate needs a loss, so snapshots could not be checked; replayed from the earliest snapshot"
            )
            good_idx, first_bad = 0, None
        elif first_bad == 0:
            return BisectResult(
                None,
                None,
                checked,
                0,
                first_bad_snapshot=snaps[0],
                interval=None,
                notes=[
                    f"the earliest snapshot ({snaps[0]}) is already bad: record with a "
                    "smaller snapshot_every, or earlier"
                ],
            )
        else:
            good_idx = (first_bad - 1) if first_bad is not None else len(snaps) - 1

        monotone = None
        if first_bad is not None and first_bad < len(snaps) - 1:
            monotone = bool(check(len(snaps) - 1))
            if not monotone:
                notes.append(
                    f"snapshot {snaps[-1]} is healthy again: the failure is transient, and binary "
                    "search may have found a later bad stretch than the first; try strategy='linear'"
                )
        good = snaps[good_idx]
        end = snaps[first_bad] if first_bad is not None else end_default
        if end <= good:
            return BisectResult(
                None,
                good,
                checked,
                0,
                interval=(good + 1, end),
                notes=[*notes, "nothing to replay after the last good snapshot"],
            )
        if precheck:
            v = self.verify(good + 1, good + 1, rtol=1e-3, atol=1e-6)
            if v.status == "diverged":
                k = good + 1
                raise ReplayMismatchError(
                    f"replaying step {k} from snapshot {good} gave loss {v.replayed.get(k)!r}, but the run recorded "
                    f"{v.recorded.get(k)!r}. batch_at({k}) must return the batch that step {k} used (steps are "
                    "0-based: the first optimizer step is step 0), and train_step must match the training loop. "
                    "Pass precheck=False to bisect anyway."
                )
            if v.status == "no_reference":
                why = "train_step returned no loss" if v.recorded else "the run recorded no loss for it"
                notes.append(
                    f"not checked: whether the replay reproduces the run (step {good + 1}: {why}), so wrong "
                    "batches would go unnoticed"
                )
        res = self.run_steps(good + 1, end, record=record, is_bad=is_bad, name=f"bisect-{good + 1}-{end}")
        reproduced = res.went_bad_at is not None
        if not reproduced:
            notes.append(
                "the failure did not reproduce on replay: check that batch_at returns the original "
                "batches and that kernels are deterministic (verify() compares replay with the record)"
            )
        return BisectResult(
            res.went_bad_at,
            good,
            checked,
            len(res.losses) or (end - good),
            first_bad_snapshot=snaps[first_bad] if first_bad is not None else None,
            interval=(good + 1, end),
            reproduced=reproduced,
            monotone=monotone,
            notes=notes,
        )

    def verify(self, start: int, stop: int, *, rtol: float = 0.0, atol: float = 0.0) -> VerifyResult:
        """Replay steps start..stop without changes and compare the losses with
        the recorded ones: ``exact`` (bit-identical), ``within_tolerance``
        (|a-b| <= atol + rtol*|b| everywhere) or ``diverged``. ``no_reference`` means that
        nothing was compared: the run recorded no loss for these steps, or ``train_step``
        returned none."""
        rec_steps, rec_vals = self.source.scalar("loss")
        recorded = {int(k): float(v) for k, v in zip(rec_steps, rec_vals) if start <= k <= stop}
        if not recorded:
            return VerifyResult("no_reference", start, stop, 0)
        res = self.run_steps(start, stop, record=False)
        first, worst, exact, ok = None, 0.0, True, True
        n = 0
        for k in sorted(recorded):
            if k not in res.losses:
                continue
            a, b = res.losses[k], recorded[k]
            n += 1
            if (math.isnan(a) and math.isnan(b)) or a == b:
                continue
            exact = False
            d = abs(a - b) if math.isfinite(a) and math.isfinite(b) else math.inf
            worst = max(worst, d)
            if not d <= atol + rtol * abs(b):
                ok = False
                if first is None:
                    first = k
        status = "no_reference" if n == 0 else "exact" if exact else "within_tolerance" if ok else "diverged"
        return VerifyResult(status, start, stop, n, first, worst, recorded, res.losses)


# --------------------------------------------------------------------------
# counterfactual changes
# --------------------------------------------------------------------------


def _slug_changes(changes) -> str:
    if not changes:
        return ""
    if callable(changes):
        return "-" + getattr(changes, "__name__", "fn")
    parts = []
    for k, v in changes.items():
        v = getattr(v, "__name__", v)
        if isinstance(v, (list, tuple)):
            v = "+".join(map(str, v))
        parts.append(f"{k}={v}")
    return "-" + ",".join(parts)


def _describe(changes) -> dict:
    if changes is None:
        return {}
    if callable(changes):
        return {"fn": getattr(changes, "__name__", "callable")}
    return {
        k: (v if isinstance(v, (int, float, str, list, tuple, bool)) or v is None else repr(v))
        for k, v in changes.items()
    }


def _apply_changes(
    model: nn.Module, optimizers: list, changes, state: dict | None = None
) -> list[Callable[[], object]]:
    """Apply changes; return functions that undo them. LR schedulers in ``state``
    get their base rates rescaled with ``lr`` / ``lr_scale``, so the change
    survives their next step instead of being overwritten by it."""
    undo: list[Callable[[], object]] = []
    if not changes:
        return undo
    if callable(changes):
        changes(model, optimizers[0] if len(optimizers) == 1 else optimizers)
        return undo
    known = {"lr", "lr_scale", "clip_grad_norm", "freeze", "weight_decay", "fn"}
    unknown = set(changes) - known
    if unknown:
        raise ValueError(f"unknown changes {sorted(unknown)}; supported: {sorted(known)}")

    scheds = [o for o in (state or {}).values() if hasattr(o, "base_lrs") and hasattr(o, "optimizer")]
    for key in ("lr", "lr_scale", "weight_decay"):
        if key not in changes:
            continue
        for opt in optimizers:
            for g in opt.param_groups:
                field_ = "weight_decay" if key == "weight_decay" else "lr"
                old = g.get(field_)
                new = changes[key] if key != "lr_scale" else old * changes[key]
                g[field_] = new
                undo.append(functools.partial(g.__setitem__, field_, old))
                if field_ != "lr":
                    continue
                for sch in scheds:
                    i = next((j for j, sg in enumerate(sch.optimizer.param_groups) if sg is g), None)
                    if i is None or i >= len(sch.base_lrs):
                        continue
                    b = sch.base_lrs[i]
                    sch.base_lrs[i] = b * (new / old) if old else new
                    undo.append(functools.partial(sch.base_lrs.__setitem__, i, b))

    if changes.get("clip_grad_norm"):
        max_norm = float(changes["clip_grad_norm"])

        def clip(opt, args, kwargs):
            params = [p for g in opt.param_groups for p in g["params"] if p.grad is not None]
            torch.nn.utils.clip_grad_norm_(params, max_norm)

        for opt in optimizers:
            h = opt.register_step_pre_hook(clip)
            undo.append(h.remove)

    if changes.get("freeze"):
        prefixes = [changes["freeze"]] if isinstance(changes["freeze"], str) else list(changes["freeze"])
        for n, p in model.named_parameters():
            if any(n == pre or n.startswith(pre + ".") for pre in prefixes) and p.requires_grad:
                p.requires_grad_(False)
                undo.append(functools.partial(p.requires_grad_, True))

    if changes.get("fn"):
        changes["fn"](model, optimizers[0] if len(optimizers) == 1 else optimizers)
    return undo


def compare(a: ReplayResult, b: ReplayResult) -> str:
    """Side-by-side loss table of two replays of the same steps."""
    steps = sorted(set(a.losses) | set(b.losses))
    lines = [f"{'step':>7} {'A':>12} {'B':>12}"]
    for s in steps:
        fa, fb = a.losses.get(s, np.nan), b.losses.get(s, np.nan)
        lines.append(f"{s:>7} {fa:>12.5g} {fb:>12.5g}")
    return "\n".join(lines)
