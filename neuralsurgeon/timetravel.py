"""Time travel: replay steps from snapshots, bisect to the first bad step, and
re-run a stretch of training with a change ("what if the LR had been lower?").

Replaying needs two things from you, because NeuralSurgeon can't know how your
loop gets its data:

    def train_step(model, optimizer, batch):    # one optimizer step, returns the loss
        x, y = batch
        loss = F.cross_entropy(model(x), y)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        return loss

    def batch_at(step):                         # the batch that step `step` used
        return dataset[step * bs:(step + 1) * bs]

    rp = ns.Replay("runs/my-run", model, opt, train_step, batch_at)
    bad = rp.bisect()                           # first step where weights/loss go non-finite
    trace = rp.run(bad.step, bad.step, hist_every=1)              # full detail of that step
    fix = rp.run(bad.step - 50, bad.step + 50, changes={"lr": 1e-4})  # counterfactual

Snapshots come from ``inspect(..., snapshot_every=N)``. A snapshot at step k
holds the state *after* step k, including RNG state, so replaying steps
k+1, k+2, ... reproduces the original run exactly as long as ``batch_at`` is
deterministic (or draws from the restored RNG in the same order as the loop).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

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
    step: int | None  # first bad step, None if the replayed range stayed good
    last_good_snapshot: int | None
    snapshots_checked: int
    steps_replayed: int

    def __repr__(self) -> str:
        if self.step is None:
            return f"BisectResult(no bad step found; {self.steps_replayed} steps replayed)"
        return (f"BisectResult(first bad step {self.step}; replayed {self.steps_replayed} steps from "
                f"snapshot {self.last_good_snapshot}, checked {self.snapshots_checked} snapshots)")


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
    def __init__(
        self,
        run: str | Path | Run,
        model: nn.Module,
        optimizers: torch.optim.Optimizer | Iterable[torch.optim.Optimizer],
        train_step: TrainStep,
        batch_at: Callable[[int], Any],
    ):
        self.source = run if isinstance(run, Run) else Run(run)
        self.model = model
        self.optimizers = [optimizers] if isinstance(optimizers, torch.optim.Optimizer) else list(optimizers)
        self.train_step = train_step
        self.batch_at = batch_at
        self.snapshots = self.source.snapshots()
        if not self.snapshots:
            raise FileNotFoundError(
                f"{self.source.path} has no snapshots: record with inspect(..., snapshot_every=N) to enable replay")

    # ------------------------------------------------------------------ core
    def _opt_arg(self):
        return self.optimizers[0] if len(self.optimizers) == 1 else self.optimizers

    def restore(self, before: int) -> int:
        """Load the latest snapshot taken before step `before`; return its step."""
        cands = [s for s in self.snapshots if s < before]
        if not cands:
            raise ValueError(f"no snapshot before step {before} (snapshots: {self.snapshots})")
        snap = cands[-1]
        self.source.load_snapshot(snap, model=self.model, optimizers=self.optimizers)
        return snap

    def _step(self, step: int) -> float | None:
        return _loss_value(self.train_step(self.model, self._opt_arg(), self.batch_at(step)))

    def run_steps(self, start: int, stop: int, *, changes: dict | Callable | None = None,
                  record: bool = True, name: str | None = None, is_bad: BadFn | None = None,
                  stop_when_bad: bool = True, **inspect_kwargs) -> ReplayResult:
        """Replay steps start..stop (inclusive). Steps between the snapshot and
        `start` are fast-forwarded without recording. Surgery done during the
        original run is applied again at the same steps."""
        snap = self.restore(start)
        rec: Session | None = None
        events = self._surgery_events()
        surgeon = None
        if events:
            from .surgery import Surgeon

            surgeon = Surgeon(self.model, self.optimizers).attach()
            # interventions made before the snapshot: their effect on weights and
            # optimizer settings is in the snapshot; hooks need re-installing
            for st, ev in events:
                if st <= snap and ev.get("op") != "reinit_apply":
                    surgeon.replay_event(ev)
            events = [(st, ev) for st, ev in events if st > snap]

        def step(s: int) -> float | None:
            if surgeon is not None:
                surgeon.step = s
                for st, ev in events:
                    if st == s:
                        surgeon.replay_event(ev)
                        if rec is not None and rec._writer is not None:
                            rec._writer.add_event(s, "surgery", replayed=True, **{
                                k: v for k, v in ev.items() if k not in ("step", "type", "time")})
            return self._step(s)

        undo: list = []
        losses: dict[int, float] = {}
        went_bad = None
        try:
            for s in range(snap + 1, start):
                step(s)
            undo = _apply_changes(self.model, self.optimizers, changes)
            if record:
                kw = dict(hist_every=1, weight_every=1, update_every=1, verbose=False, exact_nonfinite=True,
                          control=False)
                kw.update(inspect_kwargs)
                label = name or f"replay-{start}-{stop}" + _slug_changes(changes)
                rec = Session(self.model, self.optimizers, run=label, runs_dir=self.source.path / "replays",
                              start_step=start,
                              meta={"parent": self.source.name, "replay": {"start": start, "stop": stop,
                                                                       "from_snapshot": snap,
                                                                       "changes": _describe(changes)}},
                              **kw).start()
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
        return ReplayResult(start, stop, losses, Run(rec.path) if rec is not None else None,
                            _describe(changes), went_bad)

    def _surgery_events(self) -> list[tuple[int, dict]]:
        return [(int(e["step"]), e) for e in self.source.events
                if e.get("type") == "surgery" and e.get("ok") and not e.get("replayed")]

    # alias that reads well: rp.run(100, 120)
    run = run_steps  # type: ignore[assignment]

    def bisect(self, is_bad: BadFn = default_is_bad, *, until: int | None = None,
               record: bool = True) -> BisectResult:
        """Find the first step after which `is_bad(model, optimizer, loss)` holds.

        Snapshots are checked by binary search (assumes that once bad, the run
        stays bad), then the steps after the last good snapshot are replayed
        one at a time. The replay of the bad step is recorded in full detail.
        """
        checked = 0
        lo, hi = 0, len(self.snapshots) - 1
        first_bad = None
        # binary search for the first bad snapshot
        while lo <= hi:
            mid = (lo + hi) // 2
            self.source.load_snapshot(self.snapshots[mid], model=self.model, optimizers=self.optimizers)
            checked += 1
            if is_bad(self.model, self._opt_arg(), None):
                first_bad = mid
                hi = mid - 1
            else:
                lo = mid + 1
        if first_bad == 0:
            raise ValueError(f"the earliest snapshot ({self.snapshots[0]}) is already bad")
        good_idx = (first_bad - 1) if first_bad is not None else len(self.snapshots) - 1
        good = self.snapshots[good_idx]
        end = self.snapshots[first_bad] if first_bad is not None else (until if until is not None
                                                                     else self.source.num_steps - 1)
        res = self.run_steps(good + 1, end, record=record, is_bad=is_bad,
                             name=f"bisect-{good + 1}-{end}")
        return BisectResult(res.went_bad_at, good, checked, len(res.losses) or (end - good))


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
    return {k: (v if isinstance(v, (int, float, str, list, tuple, bool)) or v is None else repr(v))
            for k, v in changes.items()}


def _apply_changes(model: nn.Module, optimizers: list, changes) -> list[Callable[[], None]]:
    """Apply changes; return functions that undo them."""
    undo: list[Callable[[], None]] = []
    if not changes:
        return undo
    if callable(changes):
        changes(model, optimizers[0] if len(optimizers) == 1 else optimizers)
        return undo
    known = {"lr", "lr_scale", "clip_grad_norm", "freeze", "weight_decay", "fn"}
    unknown = set(changes) - known
    if unknown:
        raise ValueError(f"unknown changes {sorted(unknown)}; supported: {sorted(known)}")

    for key in ("lr", "lr_scale", "weight_decay"):
        if key not in changes:
            continue
        for opt in optimizers:
            for g in opt.param_groups:
                field_ = "weight_decay" if key == "weight_decay" else "lr"
                old = g.get(field_)
                g[field_] = changes[key] if key != "lr_scale" else old * changes[key]
                undo.append(lambda g=g, f=field_, o=old: g.__setitem__(f, o))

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
                undo.append(lambda p=p: p.requires_grad_(True))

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
