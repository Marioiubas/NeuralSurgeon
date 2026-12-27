"""Compare interventions from one snapshot: "would lowering the LR or clipping
have helped, and by how much?"

    rp = ns.Replay("runs/my-run", model, opt, train_step, batch_at)
    res = ns.experiment(rp, {"lr/10": {"lr_scale": 0.1}, "clip 1.0": {"clip_grad_norm": 1.0}},
                        start=400, horizon=200, seeds=[0, 1, 2], eval_fn=val_loss)
    print(res.table())

Every arm, including the unchanged control, starts from the same snapshot and
replays the same steps (same batches from ``batch_at``). With ``seeds``, each
seed reseeds the random generators at ``start`` for every arm alike, so arms of
one seed share their randomness (dropout masks, augmentations, data order drawn
from the RNG) and are compared pairwise; the spread across seeds shows how much
of a difference is noise. If training uses no randomness, all seeds give the
same trajectory and the spread is zero: the result then says so.

Read the result with its limits in mind:

- **Short horizons favour fast arms.** An arm that lowers the loss quickly
  (a higher LR) can look best over 100 steps and worse over 10,000. Prefer
  ``eval_fn`` on held-out data and the longest horizon you can afford.
- **Training loss is not generalization.** Without ``eval_fn`` the comparison
  is on the training loss of the replayed batches.
- **A few seeds are a few samples.** Differences inside the seed spread are not
  evidence of anything.
- With ``record=False`` (the default) the results are only in memory: if the
  process is killed, the arms that had finished are lost too.
- The experiment says what happens from this snapshot on; it is not a
  hyperparameter search over the whole run.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .store import json_safe
from .timetravel import Replay, default_is_bad

CONTROL = "control"


@dataclass
class ArmRun:
    arm: str
    seed: int | None
    losses: dict[int, float]
    diverged_at: int | None
    eval: float | None = None
    run_path: str | None = None
    error: str | None = None  # the arm raised (e.g. its change left nothing to train); no metric

    @property
    def final(self) -> float:
        return self.losses[max(self.losses)] if self.losses else math.nan

    @property
    def tail(self) -> float:
        """Mean loss over the last 10% of the horizon (at least 1 step)."""
        if not self.losses:
            return math.nan
        ks = sorted(self.losses)
        n = max(1, len(ks) // 10)
        return float(np.mean([self.losses[k] for k in ks[-n:]]))

    @property
    def mean(self) -> float:
        return float(np.mean(list(self.losses.values()))) if self.losses else math.nan


@dataclass
class ArmSummary:
    arm: str
    changes: Any
    runs: list[ArmRun]
    metric: str

    def _vals(self, attr: str) -> list[float]:
        return [getattr(r, attr) for r in self.runs if getattr(r, attr) is not None]

    @property
    def diverged(self) -> int:
        return sum(r.diverged_at is not None for r in self.runs)

    @property
    def failed(self) -> int:
        return sum(r.error is not None for r in self.runs)

    def value(self, attr: str | None = None) -> float:
        v = [x for x in self._vals(attr or self.metric) if math.isfinite(x)]
        return float(np.mean(v)) if v else math.nan

    def spread(self, attr: str | None = None) -> float:
        v = [x for x in self._vals(attr or self.metric) if math.isfinite(x)]
        return float(np.std(v)) if len(v) > 1 else 0.0


@dataclass
class ExperimentResult:
    start: int
    horizon: int
    seeds: list
    metric: str
    arms: dict[str, ArmSummary]
    notes: list[str] = field(default_factory=list)

    def delta(self, arm: str) -> dict:
        """Paired comparison of `arm` with the control, seed by seed.

        ``mean``: mean difference of the metric where both are finite (negative:
        the arm is lower). ``better_in``: seeds where the arm is lower, or where
        the control diverged and the arm did not; ``worse_in`` the reverse. Seeds where
        either run raised are left out of the comparison and counted in ``failed``."""
        a, c = self.arms[arm], self.arms.get(CONTROL)
        if c is None:
            raise KeyError("no control arm")
        ctrl = {r.seed: r for r in c.runs}
        d, better, worse, n, failed = [], 0, 0, 0, 0
        for r in a.runs:
            cr = ctrl.get(r.seed)
            if cr is None:
                continue
            if r.error is not None or cr.error is not None:
                failed += 1
                continue
            n += 1
            va, vc = getattr(r, self.metric), getattr(cr, self.metric)
            bad_a, bad_c = r.diverged_at is not None, cr.diverged_at is not None
            if bad_a != bad_c:
                better += bad_c
                worse += bad_a
            elif not bad_a and va is not None and vc is not None and math.isfinite(va) and math.isfinite(vc):
                d.append(va - vc)
                better += va < vc
                worse += va > vc
        return {
            "mean": float(np.mean(d)) if d else math.nan,
            "per_seed": d,
            "better_in": better,
            "worse_in": worse,
            "of": n,
            "failed": failed,
        }

    def best(self) -> str:
        """The arm with the lowest mean metric among arms that never diverged."""
        ok = {
            k: v.value() for k, v in self.arms.items() if not v.diverged and not v.failed and math.isfinite(v.value())
        }
        if not ok:
            raise ValueError("every arm diverged or failed")
        return min(ok, key=lambda k: ok[k])

    def table(self) -> str:
        """Text table comparing every variant with the baseline."""
        name = {"eval": "eval", "tail": "tail loss", "final": "final loss", "mean": "mean loss"}[self.metric]
        lines = [
            f"steps {self.start}..{self.start + self.horizon - 1}, {len(self.seeds)} seed(s), "
            f"compared on {name} (lower is better)",
            f"  {'arm':<18} {name:>12} {'± spread':>10} {'vs control':>14} {'better in':>10} {'diverged':>9}",
        ]
        for k, a in self.arms.items():
            if k == CONTROL or CONTROL not in self.arms:
                vs, wins = "", ""
            else:
                d = self.delta(k)
                vs = (
                    f"{d['mean']:+.4g}"
                    if math.isfinite(d["mean"])
                    else "failed"
                    if a.failed
                    else "ctrl diverged"
                    if self.arms[CONTROL].diverged and not a.diverged
                    else "-"
                )
                wins = f"{d['better_in']}/{d['of']}"
            lines.append(
                f"  {k:<18} {a.value():>12.5g} {a.spread():>10.2g} {vs:>14} {wins:>10} {a.diverged:>5}/{len(a.runs)}"
            )
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.table()

    def to_dict(self) -> dict:
        """JSON-ready dict of the experiment and its results: non-finite values are
        None, and every run has a ``status`` ("ok", "diverged" or "failed")."""
        return json_safe(
            {
                "start": self.start,
                "horizon": self.horizon,
                "seeds": self.seeds,
                "metric": self.metric,
                "notes": self.notes,
                "arms": {
                    k: {
                        "value": a.value(),
                        "spread": a.spread(),
                        "diverged": a.diverged,
                        "delta": self.delta(k) if CONTROL in self.arms and k != CONTROL else None,
                        "runs": [
                            {
                                "seed": r.seed,
                                "final": r.final,
                                "tail": r.tail,
                                "mean": r.mean,
                                "eval": r.eval,
                                "status": "failed" if r.error else "diverged" if r.diverged_at is not None else "ok",
                                "diverged_at": r.diverged_at,
                                "error": r.error,
                                "run": r.run_path,
                            }
                            for r in a.runs
                        ],
                    }
                    for k, a in self.arms.items()
                },
            }
        )


def _seeding(seed: int | None, changes):
    """Wrap `changes` so the RNGs are reseeded right before the measured steps."""
    if seed is None:
        return changes

    def reseed(model, opt):
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)

    if changes is None:
        return {"fn": reseed}
    if callable(changes):

        def wrapped(model, opt, _c=changes):
            reseed(model, opt)
            _c(model, opt)

        wrapped.__name__ = getattr(changes, "__name__", "fn")
        return wrapped
    changes = dict(changes)
    inner = changes.get("fn")

    def with_seed(model, opt, _i=inner):
        reseed(model, opt)
        if _i is not None:
            _i(model, opt)

    with_seed.__name__ = getattr(inner, "__name__", "seed") if inner else "seed"
    changes["fn"] = with_seed
    return changes


def experiment(
    replay: Replay,
    arms: dict[str, dict | Callable],
    *,
    start: int,
    horizon: int,
    seeds: list[int | None] | None = None,
    eval_fn: Callable[[torch.nn.Module], float] | None = None,
    metric: str | None = None,
    control: bool = True,
    record: bool = False,
    is_bad=default_is_bad,
) -> ExperimentResult:
    """Run each arm (and an unchanged control) for `horizon` steps from `start`.

    arms:    name -> changes, as ``Replay.run(changes=...)`` takes them
             ({"lr": ..., "lr_scale": ..., "clip_grad_norm": ..., "weight_decay": ...,
             "freeze": [...], "fn": callable}) or a callable(model, optimizer).
    seeds:   reseed the RNGs at `start` with each seed (None keeps the snapshot's RNG).
    eval_fn: model -> float (lower is better), called after each arm, e.g. validation loss.
    metric:  "eval" (default when eval_fn is given), "tail" (default otherwise: mean
             training loss over the last 10% of steps), "final" or "mean".
    record:  record every arm as a replay run (under <run>/replays) for the UI.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    seeds = list(seeds) if seeds else [None]
    metric = metric or ("eval" if eval_fn is not None else "tail")
    if metric == "eval" and eval_fn is None:
        raise ValueError("metric='eval' needs eval_fn")
    if metric not in ("eval", "tail", "final", "mean"):
        raise ValueError(f"unknown metric {metric!r}")
    if CONTROL in arms:
        raise ValueError(f"{CONTROL!r} is reserved for the unchanged arm")
    plan = ({CONTROL: None} if control else {}) | dict(arms)
    stop = start + horizon - 1
    out = {k: ArmSummary(k, v, [], metric) for k, v in plan.items()}
    for seed in seeds:
        for name, changes in plan.items():
            label = f"exp-{start}-{name}" + (f"-s{seed}" if seed is not None else "")
            try:
                r = replay.run_steps(
                    start,
                    stop,
                    changes=_seeding(seed, changes),
                    record=record,
                    name=label.replace("/", "_").replace(" ", "_"),
                    is_bad=is_bad,
                    stop_when_bad=True,
                )
            except Exception as e:  # one arm's failure must not discard the other arms' results
                replay.model.zero_grad(set_to_none=True)
                out[name].runs.append(ArmRun(name, seed, {}, None, error=f"{type(e).__name__}: {e}"))
                continue
            ev = None
            if eval_fn is not None and r.went_bad_at is None:
                with torch.no_grad():
                    ev = float(eval_fn(replay.model))
            out[name].runs.append(
                ArmRun(name, seed, r.losses, r.went_bad_at, ev, str(r.run.path) if r.run is not None else None)
            )
    replay.restore(start)  # leave the model as the snapshot had it, not as the last arm did

    notes = []
    if len(seeds) > 1:

        def same(runs):
            ref = runs[0].losses
            return all(
                r.losses.keys() == ref.keys()
                and np.array_equal(np.array([r.losses[k] for k in ref]), np.array(list(ref.values())), equal_nan=True)
                for r in runs[1:]
            )

        if all(same(a.runs) for a in out.values()):
            notes.append(
                "every seed gave the same trajectories: training is deterministic from "
                "this snapshot, so the seeds add no information"
            )
    if len(seeds) == 1:
        notes.append("one seed: no estimate of noise; differences may not hold under other randomness")
    if metric != "eval":
        notes.append("compared on training loss of the replayed batches; pass eval_fn for held-out data")
    if horizon < 100:
        notes.append(f"short horizon ({horizon} steps) favours arms that lower the loss quickly")
    for k, a in out.items():
        if a.failed:
            err = next(r.error for r in a.runs if r.error is not None)
            notes.append(f"{k} failed in {a.failed}/{len(a.runs)} seed(s): {err}")
        if a.diverged:
            steps = sorted({r.diverged_at for r in a.runs if r.diverged_at is not None})
            notes.append(f"{k} diverged in {a.diverged}/{len(a.runs)} seed(s) (at step {steps[0]})")
    return ExperimentResult(start, horizon, seeds, metric, out, notes)


__all__ = ["experiment", "ExperimentResult", "ArmSummary", "ArmRun", "CONTROL"]
