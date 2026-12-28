"""Diagnosis engine: detectors that turn recorded statistics into findings."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .store import Run, atomic_write

SEVERITY_RANK = {"info": 0, "warning": 1, "error": 2}


@dataclass
class Finding:
    detector: str
    severity: str  # info | warning | error
    title: str
    summary: str = ""
    step: int | None = None  # onset step
    location: str | None = None  # module / parameter where it starts
    layers: list[str] = field(default_factory=list)  # other affected tensors
    evidence: dict[str, Any] = field(default_factory=dict)
    causes: list[str] = field(default_factory=list)
    fixes: list[str] = field(default_factory=list)
    confidence: str = "high"
    kind: str | None = None  # tensor kind for the UI (act, grad, ...)
    stat: str | None = None  # stat for the UI to show
    # surgery commands that address the finding in a live run: [{"label", "command"}]
    actions: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        """JSON-ready dict, with a stable `id` built from detector, location and step."""
        d = asdict(self)
        d["id"] = f"{self.detector}:{self.location or ''}:{self.step if self.step is not None else ''}"
        return d


DetectorFn = Callable[[Run], "list[Finding] | Finding | None"]
_REGISTRY: dict[str, DetectorFn] = {}


def detector(fn: DetectorFn | None = None, *, name: str | None = None, severity: str = "warning"):
    """Register a detector. It receives a :class:`Run` and returns findings.

    It may return a Finding, a list of them, None, or a string (the title of
    a finding with the given severity)::

        @neuralsurgeon.detector(severity="warning")
        def residual_growth(run):
            steps, rms = run.series("blocks.11", "rms")
            if rms[-1] > 10 * rms[0]:
                return "Residual stream RMS grew more than 10x"
    """

    def wrap(f: DetectorFn) -> DetectorFn:
        dname = name or f.__name__

        def run_it(run: Run):
            out = f(run)
            if isinstance(out, str):
                return [Finding(dname, severity, out)]
            if out is True:
                return [Finding(dname, severity, dname.replace("_", " "))]
            return out

        _REGISTRY[dname] = run_it
        return f

    return wrap(fn) if fn is not None else wrap


def detectors() -> list[str]:
    return list(_REGISTRY)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

_KIND_RANK = {"act": 0, "loss": 1, "act_grad": 2, "grad": 3, "update": 4, "weight": 5, "opt": 6}


def execution_rank(kind: str, order: int) -> tuple[int, int]:
    """Sort key that follows execution order within one step:
    forward (by depth), loss, backward (reverse depth), optimizer update."""
    r = _KIND_RANK.get(kind, 9)
    return (r, -order if kind in ("act_grad", "grad") else order)


def _log10(a: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log10(a.astype(np.float64))
    out[~np.isfinite(out)] = np.nan
    return out


def _rolling_median(x: np.ndarray, w: int) -> np.ndarray:
    """Median of the previous w values (excluding the current one)."""
    out = np.full(len(x), np.nan)
    for i in range(1, len(x)):
        seg = x[max(0, i - w) : i]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            out[i] = np.median(seg)
    return out


def _tail(a: np.ndarray, frac: float = 0.25) -> np.ndarray:
    n = max(1, math.ceil(len(a) * frac))
    return a[-n:]


def _fmt(v: float) -> str:
    if v is None or not np.isfinite(v):
        return str(v)
    if v == 0:
        return "0"
    if abs(v) >= 1e4 or abs(v) < 1e-3:
        return f"{v:.2e}"
    return f"{v:.4g}"


def _is_matrix(t) -> bool:
    return len(t.shape) >= 2


# --------------------------------------------------------------------------
# built-in detectors
# --------------------------------------------------------------------------


@detector(name="nonfinite")
def _nonfinite(run: Run):
    run = getattr(run, "full", run)
    bad_rows = np.nonzero(run.nonfinite_rows())[0]
    ls, lv = run.scalar("loss")
    loss_bad = ls[~np.isfinite(lv)]
    first_t = int(np.min(run.steps_col[bad_rows])) if len(bad_rows) else None
    first_l = int(np.min(loss_bad)) if len(loss_bad) else None
    cands = [s for s in (first_t, first_l) if s is not None]
    if not cands:
        return None
    step = min(cands)

    rows = bad_rows[run.steps_col[bad_rows] == step]
    entries = [(run.tensors[int(run.tensor_col[r])], float(run.stat_cols["frac_nonfinite"][r])) for r in rows]
    if first_l == step:
        entries.append((None, 1.0))  # the loss itself
    entries.sort(key=lambda e: execution_rank("loss", 0) if e[0] is None else execution_rank(e[0].kind, e[0].order))
    origin, frac = entries[0]

    if origin is None:
        loc, kind = "loss", "loss"
        causes = [
            "The loss function produced NaN/Inf from finite model outputs: log(0), division by zero, "
            "or sqrt of a negative number",
            "Invalid targets (labels out of range, NaN in the data)",
        ]
        fixes = [
            "Add an epsilon inside log/div in the loss, or use a numerically stable built-in "
            "(F.cross_entropy, F.binary_cross_entropy_with_logits, logsumexp)",
            "Check the batch's targets at this step",
        ]
    else:
        loc, kind = origin.name, origin.kind
        causes, fixes = {
            "act": (
                [
                    "An operation inside this module overflowed (exp, pow, division, large matmul)",
                    "The module's input was already huge: activations grew over previous steps",
                    "Weights became non-finite after an optimizer update (check the update kind)",
                ],
                [
                    "Look at this module's activation absmax in the steps before",
                    "Lower the learning rate or clip gradients",
                    "Normalize inputs / add LayerNorm",
                ],
            ),
            "act_grad": (
                [
                    "Backward of a non-differentiable point (sqrt(0), log(0), division by ~0)",
                    "Gradient overflow in low precision (fp16)",
                ],
                ["Add epsilons to sqrt/log/div", "Use bf16 or a gradient scaler in mixed precision"],
            ),
            "grad": (
                ["Gradient overflow for this parameter", "Backward of a non-differentiable point"],
                ["Clip gradients (torch.nn.utils.clip_grad_norm_)", "Lower the learning rate"],
            ),
        }.get(kind, (["Optimizer update produced non-finite weights"], ["Lower the learning rate", "Clip gradients"]))

    label = loc if origin is None else run.label(origin.id)
    evidence: dict[str, Any] = {"nonfinite_fraction": frac, "tensors_affected": len(entries)}
    if origin is not None:
        s, a = run.series(origin.id, "absmax")
        prior = a[(s < step) & np.isfinite(a)]
        if len(prior) >= 2 and prior[0] > 0:
            evidence["absmax_growth_before"] = float(prior[-1] / prior[0])
            if prior[-1] / prior[0] > 100:
                causes.insert(
                    0,
                    f"Values in '{origin.name}' grew {_fmt(prior[-1] / prior[0])}x before "
                    "going non-finite: instability built up gradually",
                )
    return Finding(
        "nonfinite",
        "error",
        "NaN/Inf first appears in the loss" if origin is None else f"NaN/Inf first appears in {kind} of '{label}'",
        summary=f"At step {step}, the earliest non-finite value in execution order is in the "
        + ("loss." if origin is None else f"{kind} of '{label}'.")
        + f" {len(entries)} tensors were non-finite at that step.",
        step=step,
        location=loc,
        layers=[e[0].name for e in entries[1:12] if e[0] is not None],
        evidence=evidence,
        causes=causes,
        fixes=fixes,
        kind=None if origin is None else origin.kind,
        stat="frac_nonfinite",
    )


@detector(name="exploding_gradients")
def _exploding(run: Run):
    steps, gn = run.scalar("grad_norm")
    lg = _log10(gn)
    fin = lg[np.isfinite(lg)]
    # A run that goes non-finite within a few steps leaves a short series; its
    # growth still counts (ten steps from 0.3 to 1e15 is unambiguous).
    short = getattr(run, "full", run).first_nonfinite_step() is not None and len(fin) >= 4
    if len(gn) < 12 and not short:
        return None
    base = _rolling_median(lg, 20)
    jump = lg - base
    warm = 5
    idx = np.nonzero((jump > 1.5) & (np.arange(len(lg)) >= warm))[0]
    growth = None
    if len(fin) >= 4:
        k = max(3, len(fin) // 10) if len(fin) >= 10 else 2
        head, tail = np.median(fin[:k]), np.median(fin[-k:])
        growth = tail - head
    if len(idx) == 0 and not (growth is not None and growth > 3):
        return None
    if len(idx):
        onset = int(steps[idx[0]])
        factor = float(10 ** jump[idx[0]])
        title = f"Gradient norm spiked {_fmt(factor)}x above its recent baseline"
    else:
        # sustained growth: onset where it first exceeds 10x the starting level
        start = np.nanmedian(lg[: max(3, len(lg) // 10)])
        over = np.nonzero(lg > start + 1)[0]
        onset = int(steps[over[0]]) if len(over) else int(steps[0])
        factor = float(10 ** (growth or 0.0))
        title = f"Gradient norm grew {_fmt(factor)}x over the run"

    # localize: per-parameter onset of its own jump
    best = None
    for t in run.tensors_of_kind("grad"):
        s, r = run.series(t.id, "rms")
        if len(r) < 8:
            continue
        lr_ = _log10(r)
        j = lr_ - _rolling_median(lr_, 20)
        hit = np.nonzero((j > 1.0) & (np.arange(len(j)) >= warm))[0]
        if len(hit) == 0:
            continue
        cand = (int(s[hit[0]]), -float(j[hit[0]]), t.order, t.name)
        if best is None or cand < best:
            best = cand
    loc = best[3] if best else None
    if best is not None:
        onset = min(onset, best[0])
    went_bad = getattr(run, "full", run).first_nonfinite_step()
    severe = factor > 1e3 or (went_bad is not None and went_bad >= onset)
    return Finding(
        "exploding_gradients",
        "error" if severe else "warning",
        title,
        summary=(
            f"Starting at step {onset}"
            + (f", first in '{loc}'" if loc else "")
            + ". "
            + (
                f"The run went non-finite at step {went_bad}."
                if went_bad is not None and went_bad >= onset
                else "Exploding gradients usually come before a loss spike or NaNs."
            )
        ),
        step=onset,
        location=loc,
        evidence={
            "factor": factor,
            "grad_norm_at_onset": float(gn[np.searchsorted(steps, onset)]) if onset in steps else None,
        },
        causes=[
            "Learning rate too high (or warmup too short)",
            "Missing normalization or residual scaling in deep networks",
            "A bad batch (outliers, wrong labels)",
        ],
        fixes=[
            "Clip gradients: torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)",
            "Lower the learning rate or lengthen warmup",
            "Add normalization (LayerNorm/BatchNorm) near the origin layer",
        ],
        confidence="high" if len(idx) else "medium",
        kind="grad",
        stat="rms",
    )


@detector(name="vanishing_gradients")
def _vanishing(run: Run):
    ts = [t for t in run.tensors_of_kind("grad") if _is_matrix(t) and t.order < 10**6]
    if len(ts) < 3:
        return None
    med = []
    for t in ts:
        _, r = run.series(t.id, "rms")
        r = r[np.isfinite(r)]
        if len(r) < 3:
            return None  # one or two samples (often step 0, where LoRA's A matrices get no gradient) prove nothing
        med.append(float(np.median(_tail(r, 0.5))))
    med_a = np.array(med)
    k = max(1, len(ts) // 3)
    early, late = med_a[:k], med_a[-k:]
    if np.max(late) <= 0:
        return None
    ratio = float(np.max(early) / np.max(late)) if np.max(early) > 0 else 0.0
    if ratio >= 1e-3:
        return None
    # where does the biggest drop between neighbouring layers happen?
    with np.errstate(divide="ignore"):
        lm = np.log10(np.maximum(med_a, 1e-30))
    drops = lm[1:] - lm[:-1]  # positive = grows toward the output
    j = int(np.argmax(drops))
    dead = []
    for a in run.tensors_of_kind("act"):
        _, d = run.series(a.id, "dead_frac")
        d = d[np.isfinite(d)]
        if len(d) and np.median(_tail(d)) > 0.8:
            dead.append(a.name)
    title = f"Gradients vanish toward the input: early layers get {_fmt(ratio)}x the gradient of late layers"
    causes = [
        "Saturating activations (sigmoid/tanh) in a deep stack",
        "Poor initialization for the depth (weights too small)",
        "No residual connections or normalization",
    ]
    if dead:
        title = f"Gradients are blocked before reaching early layers (dead units in '{dead[0]}')"
        causes.insert(0, f"Dead ReLU units in {', '.join(repr(d) for d in dead)} pass no gradient backward")
    return Finding(
        "vanishing_gradients",
        "error" if ratio < 1e-5 else "warning",
        title,
        summary=f"Median gradient RMS falls from {_fmt(med_a[-1])} at '{ts[-1].name}' to {_fmt(med_a[0])} at "
        f"'{ts[0].name}'. The steepest drop is between '{ts[j].name}' and '{ts[j + 1].name}'.",
        step=None,
        location=ts[j].name,
        layers=[t.name for t in ts[:k]],
        evidence={"ratio_early_to_late": ratio, "grad_rms_by_depth": {t.name: float(m) for t, m in zip(ts, med)}},
        causes=causes,
        fixes=[
            "Use ReLU/GELU instead of sigmoid/tanh in hidden layers",
            "Use Kaiming/Xavier initialization matched to the activation",
            "Add residual connections or normalization layers",
        ],
        kind="grad",
        stat="rms",
    )


@detector(name="dead_units")
def _dead(run: Run):
    out = []
    for t in run.tensors_of_kind("act"):
        s, d = run.series(t.id, "dead_frac")
        ok = np.isfinite(d)
        if ok.sum() < 3:
            continue
        s, d = s[ok], d[ok]
        level = float(np.median(_tail(d)))
        if level < 0.4:
            continue
        above = np.nonzero(d >= min(0.4, level))[0]
        onset = int(s[above[0]]) if len(above) else int(s[0])
        recent = d[-max(3, len(d) // 20) :]
        if float(np.median(recent)) < 0.2:
            # fixed during the run (e.g. by reinit_dead): report it, but as resolved
            fixed_at = int(s[np.nonzero(d >= 0.4)[0][-1]]) + 1 if (d >= 0.4).any() else int(s[-1])
            out.append(
                Finding(
                    "dead_units",
                    "info",
                    f"'{run.label(t.id)}' had {level:.0%} dead units until step {fixed_at} (resolved)",
                    summary=f"Now {float(np.median(recent)):.0%} dead.",
                    step=onset,
                    location=t.name,
                    evidence={
                        "dead_fraction": level,
                        "dead_fraction_now": float(np.median(recent)),
                        "resolved_at": fixed_at,
                    },
                    kind="act",
                    stat="dead_frac",
                )
            )
            continue
        out.append(
            Finding(
                "dead_units",
                "error" if level > 0.8 else "warning",
                f"{level:.0%} of units in '{run.label(t.id)}' are dead",
                summary=f"These {t.module_type} units output zero (never positive) for every input in the batch. "
                "Dead units get no gradient and do not recover.",
                step=onset,
                location=t.name,
                evidence={"dead_fraction": level, "dead_fraction_first": float(d[0])},
                causes=[
                    "Learning rate too high: large updates push pre-activations negative",
                    "Large negative bias, or bad initialization",
                    "Inputs not normalized",
                ],
                fixes=[
                    "Lower the learning rate",
                    "Use LeakyReLU/GELU instead of ReLU",
                    "Use Kaiming initialization; add BatchNorm/LayerNorm before the activation",
                ],
                kind="act",
                stat="dead_frac",
                actions=[
                    {
                        "label": f"Revive dead units of '{t.name}' (ReDo)",
                        "command": {"op": "reinit_dead", "module": t.name},
                    }
                ],
            )
        )
    return out


@detector(name="saturation")
def _saturation(run: Run):
    out = []
    for t in run.tensors_of_kind("act"):
        s, d = run.series(t.id, "sat_frac")
        ok = np.isfinite(d)
        if ok.sum() < 3:
            continue
        level = float(np.median(_tail(d[ok])))
        if level < 0.5:
            continue
        out.append(
            Finding(
                "saturation",
                "warning",
                f"{level:.0%} of '{run.label(t.id)}' outputs are saturated",
                summary="Saturated sigmoid/tanh outputs have near-zero derivatives, which blocks gradient flow.",
                step=int(s[ok][0]),
                location=t.name,
                evidence={"saturated_fraction": level},
                causes=["Pre-activations too large (initialization or input scale)", "Learning rate too high"],
                fixes=[
                    "Normalize the input of this activation",
                    "Use ReLU/GELU in hidden layers",
                    "Use Xavier initialization for tanh/sigmoid",
                ],
                kind="act",
                stat="sat_frac",
            )
        )
    return out


def _event_finding(run: Run, type_: str) -> dict | None:
    for e in run.events:
        if e["type"] == type_:
            return e
    return None


@detector(name="grads_not_cleared")
def _zero_grad(run: Run):
    e = _event_finding(run, "grads_not_cleared")
    if not e or e.get("count", 1) < 2:
        return None
    return Finding(
        "grads_not_cleared",
        "error",
        "Gradients are never cleared between optimizer steps (missing zero_grad)",
        summary=f"On {e.get('count')} steps, starting at step {e['step']}, backward() added to gradients left over "
        "from the previous step. Gradients pile up and updates grow every step.",
        step=e["step"],
        location=e.get("param"),
        evidence={"steps_affected": e.get("count")},
        causes=["optimizer.zero_grad() (or model.zero_grad()) is not called each iteration"],
        fixes=[
            "Call optimizer.zero_grad(set_to_none=True) before loss.backward() each iteration",
            "If you accumulate gradients on purpose, zero them after each optimizer.step()",
        ],
    )


@detector(name="eval_mode_during_training")
def _eval_mode(run: Run):
    e = _event_finding(run, "eval_mode_during_training")
    if not e:
        return None
    mod = e.get("module", "<root>")
    return Finding(
        "eval_mode_during_training",
        "error",
        "Optimizer steps run while the model is in eval mode",
        summary=f"At step {e['step']} ({e.get('count')} steps in total), '{mod}' was in eval mode during "
        "optimizer.step(). Dropout is off and BatchNorm uses frozen running stats, so the model trains "
        "differently from what you intend.",
        step=e["step"],
        location=mod,
        layers=e.get("modules", []),
        evidence={"steps_affected": e.get("count")},
        causes=["model.eval() was called for validation and model.train() was not called afterwards"],
        fixes=["Call model.train() at the start of each training epoch/iteration"],
    )


@detector(name="params_without_grad")
def _no_grad(run: Run):
    e = _event_finding(run, "params_without_grad")
    if not e:
        return None
    params = e.get("params", [])
    return Finding(
        "params_without_grad",
        "warning",
        f"{e.get('count_params', len(params))} parameter(s) in the optimizer never receive a gradient",
        summary="These parameters require grad but their .grad is None at optimizer.step(). "
        "They are not being trained.",
        step=e["step"],
        location=params[0] if params else None,
        layers=params[:20],
        causes=[
            "The module is not used in forward()",
            "The computation graph is cut (.detach(), .item(), torch.no_grad(), numpy round-trip)",
            "They should have been frozen (requires_grad=False) and left out of the optimizer",
        ],
        fixes=[
            "Check forward() for detach()/no_grad around this module",
            "Remove unused parameters from the optimizer or set requires_grad=False",
        ],
    )


@detector(name="loss_dynamics")
def _loss(run: Run):
    steps, loss = run.scalar("loss")
    ok = np.isfinite(loss)
    steps, loss = steps[ok], loss[ok]
    if len(loss) < 20:
        return None
    out = []
    med = _rolling_median(loss, 50)
    mad = np.array([np.nan] + [np.median(np.abs(loss[max(0, i - 50) : i] - med[i])) for i in range(1, len(loss))])
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (loss - med) / (1.4826 * mad + 1e-12)
    # a spike rises above the median by more than the median's own magnitude
    # (loss > 2x median for positive losses; sign-safe for objectives that go negative)
    spikes = np.nonzero((z > 10) & (loss - med > np.maximum(np.abs(med), 1e-8)) & (np.arange(len(loss)) >= 10))[0]
    if len(spikes):
        i = spikes[0]
        out.append(
            Finding(
                "loss_dynamics",
                "warning",
                f"Loss spike at step {int(steps[i])}: {_fmt(loss[i])} vs recent median {_fmt(med[i])}",
                summary=f"{len(spikes)} spike(s) in total.",
                step=int(steps[i]),
                evidence={"loss": float(loss[i]), "median": float(med[i]), "spikes": len(spikes)},
                causes=["Learning rate too high", "A bad or unusual batch", "Gradient explosion in one layer"],
                fixes=["Check the gradient-norm chart at this step", "Clip gradients", "Inspect this step's batch"],
                stat="loss",
            )
        )
    n = max(5, len(loss) // 10)
    first, last = float(np.median(loss[:n])), float(np.median(loss[-n:]))
    if last < 0 and last < first - 10 * max(abs(first), 0.1):
        out.append(
            Finding(
                "loss_sign",
                "error",
                "Loss goes negative and decreases without bound: the optimizer may be maximizing the objective",
                summary=f"Loss started at {_fmt(first)} and reached {_fmt(last)}. Losses such as cross-entropy and "
                "MSE are bounded below by 0, so a negative, ever-falling loss means the objective has the wrong sign "
                "or the loss is unbounded.",
                step=int(steps[np.argmax(loss < 0)]),
                causes=[
                    "The loss is negated (loss = -criterion(...)), e.g. copied from a reward/likelihood objective",
                    "A log-likelihood is maximized with a minimizer without flipping the sign",
                    "The loss term can be made arbitrarily negative by scaling outputs",
                ],
                fixes=[
                    "Check the sign of the loss passed to backward()",
                    "Minimize the negative log-likelihood, not the log-likelihood",
                ],
                stat="loss",
            )
        )
        return out
    best = float(np.min(np.convolve(loss, np.ones(n) / n, mode="valid")))
    if last > 1.5 * best and last > first:
        out.append(
            Finding(
                "loss_dynamics",
                "warning",
                "Loss is diverging",
                summary=f"Smoothed loss reached {_fmt(best)} but ended at {_fmt(last)}, "
                f"above where it started ({_fmt(first)}).",
                step=int(steps[int(np.argmin(np.convolve(loss, np.ones(n) / n, mode="valid")))]),
                causes=[
                    "Learning rate too high for this stage of training",
                    "Instability building up (see gradient findings)",
                ],
                fixes=["Lower the learning rate or use a decay schedule", "Clip gradients"],
                stat="loss",
            )
        )
    elif len(loss) >= 100 and last >= 0.98 * first:
        out.append(
            Finding(
                "loss_dynamics",
                "info",
                "Loss is not decreasing",
                summary=f"Median loss went from {_fmt(first)} to {_fmt(last)} over {len(loss)} steps.",
                confidence="medium",
                causes=[
                    "Learning rate too low or too high",
                    "Gradients not reaching parameters (see other findings)",
                    "Labels and inputs misaligned",
                ],
                fixes=["Try to overfit a single batch first", "Sweep the learning rate"],
                stat="loss",
            )
        )
    return out


@detector(name="lr_jump")
def _lr_jump(run: Run):
    """The learning rate held steady, then rose at least 5x in one step without a
    surgery operation that explains it: a broken schedule, a unit error, a stray
    assignment. Warmup and cosine restarts are not steady beforehand, and
    decreases are not reported."""
    steps, lr = run.scalar("lr")
    if len(lr) < 8:
        return None
    explained = {
        int(e["step"])
        for e in run.events
        if e.get("type") == "surgery" and e.get("op") in ("lr", "undo") and e.get("step") is not None
    }
    for i in range(5, len(lr)):
        prev = lr[i - 5 : i]
        if not (np.all(np.isfinite(prev)) and np.all(prev > 0) and np.isfinite(lr[i])):
            continue
        before = float(np.median(prev))
        if prev.max() > 1.01 * prev.min() or lr[i] < 5 * before:
            continue
        st = int(steps[i])
        if any(abs(st - x) <= 1 for x in explained):
            continue
        after = lr[i : i + 5]
        persists = bool(np.median(after) >= 3 * before)
        ratio = float(lr[i] / before)
        return [
            Finding(
                "lr_jump",
                "warning",
                f"Learning rate jumped {ratio:.0f}x at step {st}: {_fmt(before)} -> {_fmt(lr[i])}"
                + ("" if persists else " (briefly)"),
                summary=f"It had been steady at {_fmt(before)} for the previous 5 recorded steps"
                + (" and stayed high afterwards." if persists else " and came back down within 5 steps."),
                step=st,
                evidence={"before": before, "after": float(lr[i]), "ratio": ratio, "persists": persists},
                causes=[
                    "A scheduler or schedule function that returns the wrong scale from this step on",
                    "The learning rate set in the wrong units, or assigned twice",
                    "A warm restart or phase change that was not intended",
                ],
                fixes=[
                    "Check the scheduler and anything that writes optimizer.param_groups[...]['lr'] at this step",
                    "In a live run, scale updates back down with lr_scale (works with schedulers)",
                ],
                stat="lr",
                actions=[
                    {
                        "label": f"scale updates by {1 / ratio:.2g}",
                        "command": {"op": "lr_scale", "value": round(1 / ratio, 6)},
                    }
                ],
            )
        ]
    return None


@detector(name="update_ratio")
def _update_ratio(run: Run):
    hot = []
    for t in run.tensors_of_kind("update"):
        if not _is_matrix(t):
            continue
        _s, r = run.series(t.id, "update_ratio")
        r = r[np.isfinite(r)]
        if len(r) < 3:
            continue
        level = float(np.median(r))
        if level > 0.1:
            hot.append((level, t))
    if not hot:
        return None
    hot.sort(key=lambda x: -x[0])
    level, t = hot[0]
    n = len(hot)
    return Finding(
        "update_ratio",
        "warning",
        (
            f"Each step changes '{t.name}' by {_fmt(level)}x its norm"
            + (f" ({n} weight matrices above 0.1x)" if n > 1 else "")
        ),
        summary="A healthy update-to-weight ratio is usually around 1e-3 per step. Much larger means the "
        "learning rate is too high for these parameters.",
        location=t.name,
        layers=[h[1].name for h in hot[1:]],
        evidence={"median_update_ratio": {h[1].name: h[0] for h in hot}},
        causes=["Learning rate too high"],
        fixes=["Lower the learning rate (or use a per-layer learning rate)", "Use warmup"],
        kind="update",
        stat="update_ratio",
        actions=[
            {
                "label": f"Scale updates of {'these ' + str(n) + ' layers' if n > 1 else repr(t.name)} by 0.1",
                "command": {"op": "lr_scale", "value": 0.1, "params": [h[1].name for h in hot]},
            }
        ],
    )


@detector(name="adam_eps")
def _adam_eps(run: Run):
    out = []
    for t in run.tensors_of_kind("opt"):
        if not _is_matrix(t):
            continue
        s, e = run.series(t.id, "eps_frac")
        e = e[np.isfinite(e)]
        if len(e) < 2:
            continue
        level = float(np.median(_tail(e, 0.5)))
        if level > 0.5:
            out.append(
                Finding(
                    "adam_eps",
                    "warning",
                    f"Adam's eps dominates the update for {level:.0%} of '{t.name}'",
                    summary="For these elements sqrt(v) is below 10x eps, so the effective step is scaled down "
                    "by eps: the layer learns far slower than the learning rate suggests.",
                    step=int(s[0]),
                    location=t.name,
                    evidence={"eps_dominated_fraction": level},
                    causes=[
                        "Gradients for this layer are tiny (vanishing gradients, loss scaled down)",
                        "eps too large for the gradient scale",
                    ],
                    fixes=["Fix gradient flow to this layer first", "Lower eps (e.g. 1e-8 → 1e-10)"],
                    confidence="medium",
                    kind="opt",
                    stat="eps_frac",
                )
            )
    return out


# ---- inputs, outputs and precision ----------------------------------------


def _input_tensor(run: Run):
    try:
        return run.tensor("<input>") if run.tensor("<input>").kind == "act" else None
    except KeyError:
        return None


@detector(name="repeated_batch")
def _repeated_batch(run: Run):
    t = _input_tensor(run)
    if t is None:
        return None
    steps, s1 = run.series(t.id, "mean")
    _, s2 = run.series(t.id, "rms")
    if len(s1) < 10:
        return None
    same = (s1[1:] == s1[:-1]) & (s2[1:] == s2[:-1])
    frac = float(same.mean())
    if frac < 0.5:
        return None
    first = int(steps[1:][same][0])
    return Finding(
        "repeated_batch",
        "warning",
        f"The model sees the same input batch on {frac:.0%} of steps",
        summary="Consecutive steps received inputs with identical statistics. Unless you are deliberately "
        "overfitting one batch, the data pipeline is not advancing.",
        step=first,
        location="<input>",
        evidence={"repeated_fraction": frac},
        causes=[
            "next(iter(loader)) called inside the loop (creates a fresh iterator each time)",
            "The batch variable is assigned once outside the loop",
            "Indexing the dataset with a constant offset",
        ],
        fixes=[
            "Create the iterator once: it = iter(loader), then next(it) each step",
            "Iterate with `for batch in loader:`",
        ],
        kind="act",
        stat="mean",
    )


@detector(name="input_scale")
def _input_scale(run: Run):
    t = _input_tensor(run)
    if t is None or not (t.dtype or "").startswith(("float", "bfloat", "half")):
        return None
    _, rms = run.series(t.id, "rms")
    _, mean = run.series(t.id, "mean")
    _, std = run.series(t.id, "std")
    ok = np.isfinite(rms)
    if ok.sum() < 3:
        return None
    r, m, sd = float(np.median(rms[ok])), float(np.median(mean[ok])), float(np.median(std[ok]))
    if r < 20 and not (abs(m) > 5 * max(sd, 1e-12) and abs(m) > 1):
        return None
    return Finding(
        "input_scale",
        "info",
        f"Inputs are not normalized (RMS {_fmt(r)}, mean {_fmt(m)}, std {_fmt(sd)})",
        summary="Networks train most easily on inputs with mean ~0 and std ~1. Large or offset inputs "
        "saturate activations and make the first layer's gradients huge.",
        location="<input>",
        evidence={"rms": r, "mean": m, "std": sd},
        causes=["Raw pixel values (0-255) or unscaled features"],
        fixes=[
            "Standardize inputs: (x - mean) / std computed on the training set",
            "For images: ToTensor() + Normalize(mean, std)",
        ],
        confidence="medium",
        kind="act",
        stat="rms",
    )


@detector(name="loss_at_chance")
def _loss_at_chance(run: Run):
    steps, loss = run.scalar("loss")
    ok = np.isfinite(loss)
    steps, loss = steps[ok], loss[ok]
    if len(loss) < 50:
        return None
    if run.meta.get("loss_kind") in ("regression", "binary"):
        return None  # ln(c) is only the chance level of a c-class cross-entropy
    try:
        out = run.tensor("<output>")
    except KeyError:
        return None
    if not out.shape or out.shape[-1] < 2:
        return None
    c = out.shape[-1]
    chance = math.log(c)
    tail = float(np.median(_tail(loss)))
    if abs(tail - chance) / chance > 0.03:
        return None
    return Finding(
        "loss_at_chance",
        "warning",
        f"Loss is stuck at ln({c}) = {chance:.3f}: the model predicts every class equally",
        summary=f"With {c} outputs, cross-entropy of a uniform prediction is ln({c}). The loss has stayed "
        f"there ({_fmt(tail)}), so the model has learned nothing beyond the class prior.",
        step=int(steps[0]),
        location="<output>",
        evidence={"loss_tail": tail, "chance_loss": chance, "classes": c},
        causes=[
            "Labels shuffled independently of inputs, or misaligned with them",
            "Gradients not reaching the network (see other findings)",
            "Learning rate far too low, or far too high",
        ],
        fixes=[
            "Check that inputs and labels come from the same index",
            "Try to overfit a single batch: if loss stays at chance, the bug is in the model or loss",
        ],
        stat="loss",
    )


@detector(name="activation_growth")
def _activation_growth(run: Run):
    hot = []
    # Hidden layers only: logits are expected to grow as the model gets confident.
    # The last layer that ran is taken to produce the logits, and so is any layer
    # with the model output's shape (an auxiliary head may run after the main one).
    acts = [t for t in run.tensors_of_kind("act") if t.name not in ("<input>", "<output>")]
    out = next((t for t in run.tensors_of_kind("act") if t.name == "<output>"), None)
    out_shape = list(out.shape) if out is not None and out.shape else None
    hidden = [t for t in acts[:-1] if out_shape is None or list(t.shape) != out_shape]
    for t in hidden:
        _s, r = run.series(t.id, "rms")
        ok = np.isfinite(r) & (r > 0)
        if ok.sum() < 20:
            continue
        r = r[ok]
        n = max(3, len(r) // 10)
        g = float(np.median(r[-n:]) / max(np.median(r[:n]), 1e-30))
        if g > 30:
            hot.append((g, t))
    if not hot:
        return None
    hot.sort(key=lambda x: -x[0])
    g, t = hot[0]
    return Finding(
        "activation_growth",
        "warning",
        f"Activations of '{run.label(t.id)}' grew {_fmt(g)}x during training"
        + (f" ({len(hot)} layers above 30x)" if len(hot) > 1 else ""),
        summary="Activations that keep growing usually come before overflow in low precision or a loss spike.",
        location=t.name,
        layers=[h[1].name for h in hot[1:12]],
        evidence={"growth": {h[1].name: h[0] for h in hot}},
        causes=[
            "Weights growing without weight decay",
            "No normalization in a deep or residual stack",
            "Learning rate too high",
        ],
        fixes=["Add weight decay (AdamW)", "Add LayerNorm/RMSNorm", "Lower the learning rate"],
        kind="act",
        stat="rms",
    )


_FP_MAX: dict[str | None, float] = {
    "float16": 65504.0,
    "bfloat16": 3.39e38,
    "float8_e4m3fn": 448.0,
    "float8_e5m2": 57344.0,
}


def _uses_grad_scaler(run: Run) -> bool:
    return bool(run.meta.get("grad_scaler")) or "amp/scale" in run.scalars


@detector(name="precision_headroom")
def _precision(run: Run):
    hot = []
    # Under a GradScaler, gradients are recorded scaled; pushing them toward the
    # float16 limit is the scaler's job (amp_scale reports when that goes wrong).
    kinds = ("act",) if _uses_grad_scaler(run) else ("act", "act_grad", "grad")
    for t in run.tensors:
        lim = _FP_MAX.get(t.dtype or "")
        if lim is None or t.kind not in kinds:
            continue
        _s, a = run.series(t.id, "absmax")
        a = a[np.isfinite(a)]
        if not len(a):
            continue
        peak = float(a.max())
        if peak > 0.1 * lim:
            hot.append((peak / lim, t, peak))
    if not hot:
        return None
    hot.sort(key=lambda x: -x[0])
    frac, t, peak = hot[0]
    return Finding(
        "precision_headroom",
        "error" if frac > 0.5 else "warning",
        f"'{run.label(t.id)}' ({t.kind}) reached {frac:.0%} of the {t.dtype} maximum",
        summary=f"Peak |value| {_fmt(peak)} against a limit of {_fmt(_FP_MAX[t.dtype])}. Values past the "
        "limit become Inf.",
        location=t.name,
        layers=[h[1].name for h in hot[1:12]],
        evidence={"peak": peak, "fraction_of_max": frac, "dtype": t.dtype},
        causes=["Large activations in low precision", "Loss scale too high (fp16 gradients)"],
        fixes=[
            "Use bfloat16 instead of float16",
            "Keep this layer in float32 (autocast exclusion)",
            "Use torch.cuda.amp.GradScaler / lower the initial loss scale",
        ],
        kind=t.kind,
        stat="absmax",
        actions=[{"label": f"Run '{t.name}' in float32", "command": {"op": "fp32", "module": t.name}}]
        if t.kind == "act"
        else [],
    )


@detector(name="amp_scale")
def _amp_scale(run: Run):
    """GradScaler's loss scale held below 1, or many recent steps skipped."""
    s, v = run.scalar("amp/scale")
    ks, kv = run.scalar("amp/skipped")
    if len(v) < 4 or len(kv) < 8:
        return None
    late = v[len(v) // 2 :]
    med = float(np.median(late))
    tail = kv[len(kv) // 2 :]
    n_skip, n_tail = int((tail > 0).sum()), len(tail)
    ev = {
        "median_scale_second_half": med,
        "min_scale": float(v.min()),
        "skipped_total": int((kv > 0).sum()),
        "skipped_second_half": n_skip,
        "steps_second_half": n_tail,
    }
    causes = [
        "The loss is multiplied by a large factor (a loss weight, reduction='sum' over many elements)",
        "Unnormalized inputs or very large activations make gradients large",
    ]
    fixes = [
        "Use mean reduction, or scale loss weights down",
        "Normalize inputs; check for exploding activations",
        "Train in bfloat16, which has float32's range and needs no loss scaling",
    ]
    if med < 1.0:
        first = int(s[np.argmax(v < 1.0)])
        return Finding(
            "amp_scale",
            "warning",
            f"GradScaler's loss scale stays below 1 (median {_fmt(med)} over the second half)",
            summary="Gradients exceed the float16 range even without scaling, so the scaler shrinks them; "
            "gradient components below about 6e-8 / scale then underflow to zero.",
            step=first,
            evidence=ev,
            causes=causes,
            fixes=fixes,
            stat="amp/scale",
        )
    if n_skip >= 3 and n_skip / n_tail >= 0.2:
        first = int(ks[len(kv) // 2 :][np.argmax(tail > 0)])
        return Finding(
            "amp_scale",
            "warning",
            f"GradScaler skipped {n_skip} of the last {n_tail} optimizer steps",
            summary="A skipped step finds inf/NaN in the scaled gradients and does not update the model. "
            "After the first few steps this should be rare (about one per growth_interval).",
            step=first,
            evidence=ev,
            causes=[*causes, "growth_interval too short or growth_factor too large"],
            fixes=fixes,
            stat="amp/skipped",
        )
    return None


def _labels(run: Run, key: str) -> np.ndarray:
    return run.scalar(f"labels/{key}")[1]


@detector(name="ignored_labels")
def _ignored_labels(run: Run):
    """Nearly every target is ignore_index, so almost nothing contributes to the loss."""
    s, ign = run.scalar("labels/ignored")
    if len(ign) < 3:
        return None
    med = float(np.median(ign))
    if med < 0.95:
        return None
    return Finding(
        "ignored_labels",
        "error" if med >= 1.0 else "warning",
        f"{med:.0%} of the target labels are ignore_index (-100)",
        summary="Only the remaining positions produce a loss and gradients; the model learns from almost none "
        "of the data.",
        step=int(s[0]),
        evidence={"median_ignored_share": med, "min_ignored_share": float(ign.min())},
        causes=[
            "Prompt/response masking that also masks the response (an off-by-one or length bug)",
            "Truncation that cuts every sequence before its first labeled token",
            "A collator that sets every label to -100",
        ],
        fixes=[
            "Print one batch's labels next to its input_ids and check where -100 starts and stops",
            "Check max_length against prompt lengths",
        ],
        stat="labels/ignored",
    )


@detector(name="padding_in_loss")
def _padding_in_loss(run: Run):
    """One token makes up a large share of sequence targets and nothing is ignored: padding is trained on."""
    seq = _labels(run, "sequence")
    ign, share, val = _labels(run, "ignored"), _labels(run, "top_share"), _labels(run, "top_value")
    if len(seq) < 3 or np.median(seq) < 0.5 or len(share) != len(val):
        return None
    if float(np.max(ign)) > 0.001:
        return None  # something is masked: padding is probably handled
    med = float(np.median(share))
    vals, counts = np.unique(val, return_counts=True)
    top = vals[np.argmax(counts)]
    if med < 0.25 or int(np.max(counts)) < 0.8 * len(val):
        return None
    s = run.scalar("labels/top_share")[0]
    return Finding(
        "padding_in_loss",
        "warning",
        f"Label {int(top)} is {med:.0%} of the targets and no label is ignored",
        summary="That is usually the padding token: the loss trains the model to predict padding, which is easy "
        "and drowns out the real tokens.",
        step=int(s[0]),
        evidence={"token": int(top), "median_share": med, "ignored_share": float(np.max(ign))},
        causes=["Labels copied from input_ids without replacing padding with -100"],
        fixes=[
            "Set labels[attention_mask == 0] = -100 (or use DataCollatorForLanguageModeling)",
            "Pass ignore_index / the pad id to the loss",
        ],
        stat="labels/top_share",
    )


@detector(name="unshifted_labels")
def _unshifted_labels(run: Run):
    """Labels equal the inputs at the same positions and the loss collapses: the model copies its input."""
    if run.meta.get("labels_shifted_by_model"):
        return None  # Hugging Face causal LMs take labels == input_ids and shift inside the model
    seq, same, ign = _labels(run, "sequence"), _labels(run, "same_as_input"), _labels(run, "ignored")
    if len(same) < 3 or len(seq) < 3 or np.median(seq) < 0.5 or float(np.median(same)) < 0.98:
        return None
    if len(ign) and float(np.median(ign)) >= 0.5:
        return None  # few labeled positions can be easy to predict; ignored_labels covers heavy masking
    s, loss = run.scalar("loss")
    loss = loss[np.isfinite(loss)]
    if len(loss) < 20:
        return None
    head = float(np.median(loss[:5]))
    tail = float(np.median(loss[-max(5, len(loss) // 5) :]))
    if not (head > 1.0 and tail < 0.05):
        return None
    return Finding(
        "unshifted_labels",
        "warning",
        f"Labels equal the inputs and the loss fell from {_fmt(head)} to {_fmt(tail)}",
        summary="Next-token prediction compares the output at position t with the token at t+1. Here labels match "
        "input_ids position by position and the loss went to about zero: the model is probably learning to copy "
        "its input.",
        step=int(s[0]),
        evidence={"same_as_input": float(np.median(same)), "loss_start": head, "loss_end": tail},
        causes=[
            "A custom model computes the loss on logits and labels without shifting them",
            "Labels shifted twice, or not at all, in a custom collator",
        ],
        fixes=[
            "Compare logits[:, :-1] with labels[:, 1:]",
            "Hugging Face *ForCausalLM models shift internally: pass labels = input_ids unshifted",
        ],
        confidence="medium",
        stat="loss",
    )


# --------------------------------------------------------------------------
# entry points
# --------------------------------------------------------------------------


# Code bugs and NaN origins first: they explain most of the other findings.

# ----------------------------------------------------------- distributed


def _first_mismatch(run: Run, ref: Run, kind: str, rtol: float = 1e-5):
    """Earliest (step, tensor, stat, mine, theirs) where the two ranks differ."""
    first = None
    for t in run.tensors_of_kind(kind):
        try:
            rt = ref.tensor(t.name, kind)
        except (KeyError, IndexError):
            continue
        for stat in ("rms", "mean"):
            s1, v1 = run.series(t.id, stat)
            s2, v2 = ref.series(rt.id, stat)
            common, i1, i2 = np.intersect1d(s1, s2, return_indices=True)
            if not len(common):
                continue
            a, b = v1[i1].astype(float), v2[i2].astype(float)
            both = np.isfinite(a) & np.isfinite(b)
            bad = np.nonzero(both & (np.abs(a - b) > rtol * np.maximum(np.abs(a), np.abs(b)) + 1e-12))[0]
            if len(bad):
                j = bad[0]
                cand = (int(common[j]), t.name, stat, float(a[j]), float(b[j]))
                if first is None or cand[0] < first[0]:
                    first = cand
    return first


EVAL_LOSS_KEYS = ("eval/loss", "val/loss", "validation/loss", "eval_loss", "val_loss")


@detector(name="overfitting")
def _overfitting(run: Run):
    """Validation loss climbs away from its minimum while training loss keeps falling."""
    key, es, ev = None, np.zeros(0), np.zeros(0)
    for k in EVAL_LOSS_KEYS:
        es, ev = run.scalar(k)
        if len(ev):
            key = k
            break
    ok = np.isfinite(ev)
    es, ev = es[ok], ev[ok]
    if key is None or len(ev) < 4:
        return None
    best = int(np.argmin(ev))
    if best > len(ev) - 3:
        return None  # need at least two evaluations after the minimum
    lo, last = float(ev[best]), float(ev[-1])
    rise = last - lo
    if not (np.all(ev[-2:] > lo) and rise > max(0.1 * abs(lo), 0.02)):
        return None
    ts, tl = run.scalar("loss")
    fin = np.isfinite(tl)
    ts, tl = ts[fin], tl[fin]
    at_best = tl[(ts <= es[best]) & (ts > es[best] - max(5, len(tl) // 20))]
    tail = tl[-max(3, len(tl) // 10) :]
    if len(at_best) == 0 or len(tail) == 0:
        return None
    train_then, train_now = float(np.median(at_best)), float(np.median(tail))
    if train_now >= train_then - 0.02 * max(abs(train_then), 1e-8):
        return None  # training loss is not improving either: not overfitting
    severity = "warning"
    return Finding(
        "overfitting",
        severity,
        f"Validation loss rose {rise / max(abs(lo), 1e-12):.0%} from its minimum at step {int(es[best])} "
        "while training loss kept falling",
        summary=f"Validation loss: {_fmt(lo)} at step {int(es[best])}, {_fmt(last)} at the end. Training loss: "
        f"{_fmt(train_then)} then, {_fmt(train_now)} now. The model is memorizing the training data instead of "
        "learning what generalizes; the weights from around step "
        f"{int(es[best])} are likely the best ones.",
        step=int(es[best]),
        evidence={
            "eval_key": key,
            "best_eval_step": int(es[best]),
            "best_eval_loss": lo,
            "last_eval_loss": last,
            "train_loss_at_best": train_then,
            "train_loss_now": train_now,
        },
        causes=[
            "Too many epochs or steps for the amount of data",
            "Learning rate too high for fine-tuning",
            "Too little, or too repetitive, training data",
            "Too much capacity (LoRA rank, trainable layers) for the task",
        ],
        fixes=[
            f"Stop at about step {int(es[best])} (early stopping) and keep that checkpoint",
            "Train for fewer epochs or lower the learning rate",
            "Add more varied examples, or deduplicate the data",
            "Raise dropout or weight decay, or lower the LoRA rank",
        ],
        stat=key,
    )


@detector(name="rank_desync")
def _rank_desync(run: Run):
    """Data-parallel replicas must hold the same weights and, after the
    all-reduce, the same gradients. Compares this rank with another rank."""
    from .distributed import group_of

    full = getattr(run, "full", run)
    g = group_of(full.path)
    if g is None or len(g[1]) < 2:
        return None
    me = full.path.resolve()
    others = [p for p in g[1] if p.resolve() != me]
    ref = Run(others[0])
    rank, other = full.meta.get("rank"), ref.meta.get("rank")
    out = []
    grad = _first_mismatch(run, ref, "grad")
    if grad is not None:
        step, name, stat, a, b = grad
        out.append(
            Finding(
                "rank_desync",
                "error",
                f"Gradients differ between rank {rank} and rank {other} at step {step}: they are not being averaged",
                summary=f"'{name}' gradient {stat} is {_fmt(a)} on rank {rank} and {_fmt(b)} on rank {other}. "
                "With DistributedDataParallel every rank holds the all-reduced (averaged) gradient when "
                "optimizer.step() runs, so the values must match.",
                step=step,
                location=name,
                evidence={"rank": rank, "other_rank": other, "tensor": name, "stat": stat, "value": a, "other": b},
                causes=[
                    "The model isn't wrapped in DistributedDataParallel (or the optimizer holds the unwrapped "
                    "module's parameters while forward runs a different copy)",
                    "The last micro-batch ran inside no_sync(), so gradients were never all-reduced",
                    "Some parameters live outside the DDP module (e.g. in the loss) and are not synchronized",
                ],
                fixes=[
                    "Wrap the model: model = DDP(model) and call forward on the wrapped model",
                    "Leave no_sync() for every micro-batch except the last one before optimizer.step()",
                    "Move all trainable parameters into the wrapped module",
                ],
                kind="grad",
                stat=stat,
            )
        )
    weight = _first_mismatch(run, ref, "weight")
    if weight is not None:
        step, name, stat, a, b = weight
        out.append(
            Finding(
                "rank_desync",
                "error",
                f"Replicas have drifted apart: rank {rank} and rank {other} hold different weights from step {step}",
                summary=f"'{name}' {stat} is {_fmt(a)} on rank {rank} and {_fmt(b)} on rank {other}. Each rank "
                "trains its own copy, so the ranks now train different models and checkpoints from one rank "
                "don't represent the others.",
                step=step,
                location=name,
                evidence={"rank": rank, "other_rank": other, "tensor": name, "stat": stat, "value": a, "other": b},
                causes=[
                    "Gradients are not averaged (see the gradient finding, if any)",
                    "A change applied on one rank only: learning rate, a scheduler stepped a different number "
                    "of times, gradient clipping by a per-rank norm, or weights edited in place",
                    "Different initial weights on each rank, with parameters created after DDP was constructed",
                ],
                fixes=[
                    "Apply schedule and hyperparameter changes identically on every rank",
                    "Send live surgery to the group (rank 0), which applies it on every rank at the same step",
                    "Seed every rank identically before building the model, then wrap it in DDP",
                ],
                kind="weight",
                stat=stat,
            )
        )
    return out or None


@detector(name="lost_records")
def _lost_records(run: Run):
    """Steps, events or snapshots that could not be written, so this record has gaps."""
    full = getattr(run, "full", run)
    lost = {k: int(v) for k, v in (full.meta.get("dropped_records") or {}).items()}
    gaps = [e for e in full.events if e.get("type") == "dropped_records"]
    snaps = [e for e in full.events if e.get("type") == "snapshot_failed"]
    parts = [
        f"{n} {what}{'' if n == 1 else 's'}"
        for n, what in (
            (lost.get("steps", 0), "recorded step"),
            (lost.get("events", 0), "event"),
            (len(snaps), "snapshot"),
        )
        if n
    ]
    if not parts and not lost.get("batches"):
        return None
    where = [[e["first_step"], e["step"]] for e in gaps if e.get("first_step", -1) >= 0]
    reasons = sorted({str(e.get("reason") or e.get("error")) for e in [*gaps, *snaps]} - {"None"})
    steps = [w[0] for w in where] + [e["step"] for e in snaps]
    return Finding(
        "lost_records",
        "warning",
        "Part of this run was not recorded",
        summary=f"Not written: {', '.join(parts) or 'some data'}. The training went on, but the other findings "
        "say nothing about what is missing: a problem in the gap would not show.",
        step=min(steps) if steps else None,
        evidence={"dropped_records": lost, "failed_snapshots": len(snaps), "gaps": where[:50], "reasons": reasons[:10]},
        causes=["The disk is full or failed", "The disk is slower than the data comes in (the queue is bounded)"],
        fixes=[
            "Free space, or record to another disk (runs_dir=)",
            "Record less: profile='light', a larger snapshot_every, a smaller keep_snapshots",
        ],
    )


@detector(name="memory_pressure")
def _memory_pressure(run: Run):
    full = getattr(run, "full", run)
    peak, total = full.scalars.get("mem/peak"), full.scalars.get("mem/device_total")
    if peak is None or total is None or not len(peak[1]) or not len(total[1]):
        return None
    i = int(np.nanargmax(peak[1]))
    frac = float(peak[1][i]) / max(float(total[1][-1]), 1.0)
    if frac < 0.9:
        return None
    from .memory import fmt_bytes, report

    rep = report(full)
    parts = {k: rep.get(k) for k in ("params", "grads", "optimizer", "activations")}
    biggest = max((k for k, v in parts.items() if v), key=lambda k: parts[k] or 0, default=None)
    return Finding(
        "memory_pressure",
        "warning",
        f"Peak GPU memory reached {frac:.0%} of the device ({fmt_bytes(peak[1][i])} of {fmt_bytes(total[1][-1])})",
        summary="A longer sequence, a bigger batch or fragmentation can push this run out of memory. "
        + ", ".join(f"{k} {fmt_bytes(v)}" for k, v in parts.items() if v is not None)
        + "."
        + (f" The largest part is {biggest}." if biggest else ""),
        step=int(peak[0][i]),
        evidence={"peak": float(peak[1][i]), "device_total": float(total[1][-1]), **parts},
        causes=[
            "Activations grow with batch size and sequence length",
            "Adam keeps two extra copies of every parameter",
            "Float32 training where bf16/fp16 autocast would do",
        ],
        fixes=[
            "Lower the batch size and use gradient accumulation",
            "Activation checkpointing (torch.utils.checkpoint) for the largest blocks",
            "Mixed precision (torch.autocast) or a lower-memory optimizer",
            "neuralsurgeon memory <run> --batch N to see the forecast",
        ],
        stat="loss",
    )


_PRIORITY = {
    "rank_desync": 0,
    "grads_not_cleared": 0,
    "eval_mode_during_training": 0,
    "params_without_grad": 0,
    "loss_sign": 0,
    "repeated_batch": 0,
    "lr_jump": 0,
    "loss_at_chance": 1,
    "precision_headroom": 1,
    "nonfinite": 1,
    "exploding_gradients": 1,
}


def analyze(path: str | Path | Run, write: bool = True) -> list[dict]:
    """Run every detector over a recorded run and return its findings, most severe first.

    `path` is a run directory or an already opened `Run` (which is not
    modified). With `write`, the findings are also saved to the run's
    findings.json, unless the run is still going on: they are about a part of it.

    The findings are about the steps recorded when `path` was read. For a `Run`
    opened while it was going on, that stays so after the run has ended; pass
    its path to analyze all of it.
    """
    from .surgery import live

    given = path
    full = path if isinstance(path, Run) else Run(path)
    path = full.path
    bad = full.first_nonfinite_step()
    # Other detectors only look at the run before the first NaN/Inf: after it,
    # every statistic is garbage and would produce misleading findings.
    run = full.until(bad) if bad is not None else full
    run.full = full
    findings: list[Finding] = []
    for name, fn in _REGISTRY.items():
        try:
            res = fn(run)
        except Exception as e:  # a broken detector must not hide the others
            res = [
                Finding(
                    name,
                    "info",
                    f"Detector '{name}' failed: {e!r}",
                    confidence="low",
                    evidence={"detector_error": repr(e)},
                )
            ]
        if res is None:
            continue
        if isinstance(res, Finding):
            res = [res]
        findings.extend(res)
    expected = set(full.meta.get("expect") or ())
    for f in findings:
        if f.detector in expected and f.severity in ("warning", "error"):
            f.evidence = {**(f.evidence or {}), "declared_expected": True, "severity_was": f.severity}
            f.severity = "info"
            f.title = "(expected) " + f.title
    findings.sort(
        key=lambda f: (
            -SEVERITY_RANK.get(f.severity, 0),
            _PRIORITY.get(f.detector, 2),
            f.step if f.step is not None else 10**12,
        )
    )
    out = [f.to_dict() for f in findings]
    if not write:
        return out
    # Findings about a part of a run must not speak for all of it, so none are saved for a live
    # run. One without a heartbeat was killed, or is only busy: then it can end at any moment here.
    partial = full.meta.get("status") == "running"
    if partial and _status(path) == "running" and live(path) is not None:
        return out
    file = Path(path) / "findings.json"
    if not partial or _status(path) == "running":
        text = json.dumps(out, indent=1, default=_jd)
        atomic_write(file, lambda tmp: tmp.write_text(text))
        if not partial or _status(path) == "running":
            return out  # if the run ends from here on, it removes the file
        file.unlink(missing_ok=True)
    whole = analyze(path)
    return out if isinstance(given, Run) else whole


def _status(path: Path) -> str | None:
    return json.loads((path / "meta.json").read_text()).get("status")


def _jd(o):
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    return str(o)


_ICON = {"error": "✖", "warning": "⚠", "info": "ℹ"}


def surgery_command(run: str | Path, command: dict) -> str:
    """The ``neuralsurgeon surgery`` command line for a finding's action."""
    import shlex

    parts = ["neuralsurgeon", "surgery", str(run), str(command["op"])]
    for k, v in command.items():
        if k == "op":
            continue
        if isinstance(v, (list, tuple)) and k in ("params", "groups"):
            v = ",".join(map(str, v))
        elif not isinstance(v, str):
            v = json.dumps(v)
        parts.append(f"{k}={v}")
    return " ".join(shlex.quote(p) for p in parts)


def _first_sentence(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    end = text.find(". ")
    if end != -1:
        text = text[: end + 1]
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def format_findings(findings: list[dict], header: str | None = None, run: str | Path | None = None) -> str:
    """Findings as terminal text: what, where, the detector id, one fix, and,
    given the run's path, the surgery command for each suggested action."""
    lines = []
    if header:
        lines.append(header)
    if not findings:
        lines.append("  ✔ no problems found")
        return "\n".join(lines)
    flagged = []
    for f in findings:
        where = []
        if f.get("step") is not None:
            where.append(f"step {f['step']}")
        if f.get("location"):
            where.append(f["location"])
        lines.append(
            f"  {_ICON.get(f['severity'], '-')} [{f['severity']}] {f['title']}"
            + (f"  ({', '.join(where)})" if where else "")
            + f"  [{f['detector']}]"
        )
        if f.get("summary"):
            lines.append(f"      {_first_sentence(f['summary'])}")
        if f.get("fixes"):
            lines.append(f"      try: {f['fixes'][0]}")
        if run is not None:
            for act in f.get("actions") or []:
                lines.append(f"      live: {surgery_command(run, act['command'])}")
        if f["severity"] == "warning" and f["detector"] not in flagged:
            flagged.append(f["detector"])
    if flagged:
        lines.append(
            "  If a warning is intended (a test, a known quirk), pass "
            f"expect={flagged!r} to inspect() to mark it expected."
        )
    return "\n".join(lines)
