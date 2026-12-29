"""CKP-2: which stored snapshot of a recorded run is still good? Not part of NeuralSurgeon (CKP2_RESULTS.md).

``check_snapshots`` reads a run directory and reports. It loads nothing into your model, writes
nothing, and never goes back by itself. How it was tested: ``experiments/checkpoint_check``.

1. Do the books balance? Adam's squares follow exactly from the recorded gradients, its step
   count from the steps, and a weight cannot get further than its recorded updates carried it.
2. Do loss, gradient, inputs or learning rate jump? With a model and examples also: does the
   loss on the same examples rise, do units fall silent?
3. If something broke: does the damage that is left in the newest snapshot cost more than the
   steps that going back throws away? This part is an estimate.
"""

from __future__ import annotations

import copy
import itertools
import math
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from neuralsurgeon.store import Run, capture_rng_state, restore_rng_state, safe_load
from neuralsurgeon.surgery import live

# Beyond this it is a sign of a break. Set on practice runs of small networks.
LIMITS = {
    "adam squares": 0.01,  # against what the recorded gradients give, log10
    "adam average": 0.02,  # against the most that the recorded gradients allow, log10
    "adam steps": 0.5,
    "weights moved": 1.5,  # against the recorded updates
    "farthest weight": 4.0,  # in learning rates of all steps between the two snapshots
    "learning rate": 1.5,  # peak against both snapshots
    "loss jump": 9.0,  # in spreads of the hundred steps before
    "gradient jump": 15.0,
    "input jump": 7.0,
    "loss on examples": 0.25,  # rise
    "silent units": 0.15,  # share of a layer's units
    "variety": 0.15,  # loss of independent directions in a layer, log10
}
AHEAD = (0, 125, 250, 500, 1000, 2000)  # steps for which Adam's memory is followed


@dataclass
class SnapshotReport:
    """What :func:`check_snapshots` found. ``print`` it, or use :meth:`to_dict`.

    ``advice`` is ``"go on"``, ``"go back"`` (to ``go_back_to``) or ``"cannot tell"`` (see
    ``reason``). ``damage`` is an estimate, in training steps. "Go on" means that no break was
    found, or none that is worth the steps thrown away. It does not mean that the run is healthy.
    """

    run: str
    advice: str = "cannot tell"
    go_back_to: int | None = None
    reason: str | None = None
    before_break: int | None = None  # the newest snapshot from before the break
    break_: dict | None = None
    damage: dict | None = None
    snapshots: list[dict] = field(default_factory=list)
    not_checked: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """JSON-ready dict. A number that is missing or not finite is None."""

        def plain(v):
            if isinstance(v, dict):
                return {str(k): plain(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [plain(x) for x in v]
            if isinstance(v, (float, np.floating)):
                return float(v) if math.isfinite(v) else None
            return int(v) if isinstance(v, np.integer) else v

        out = plain(asdict(self))
        return {"experimental": True} | {("break" if k == "break_" else k): v for k, v in out.items()}

    def __str__(self) -> str:
        to = f" to step {self.go_back_to}" if self.go_back_to is not None else ""
        lines = [f"{self.run}: {self.advice}{to}  (experimental)"]
        if self.reason:
            lines.append(f"  {self.reason}")
        if self.break_:
            lines.append(f"  break between the snapshots of steps {self.break_['after']} and {self.break_['by']}")
        if self.damage:
            parts = ", ".join(f"{k} {v}" for k, v in self.damage["parts"].items() if v)
            lines.append(f"  estimated damage in the newest snapshot: {self.damage['steps']} steps ({parts or 'none'})")
            lines.append(f"  going back throws away: {self.damage['steps_thrown_away']} steps")
        for s in self.snapshots:
            signs = "; ".join(f"{x['sign']} {_short(x['value'])} (limit {x['limit']:g})" for x in s["signs"])
            lines.append(f"  step {s['step']:>7}  {s['verdict']}" + (f"  {signs}" if signs else ""))
        lines += [f"  not checked: {k} ({why})" for k, why in self.not_checked.items()]
        return "\n".join(lines)


def _short(v: float) -> str:
    return f"{v:.3g}" if math.isfinite(v) else "not finite"


class CannotTell(Exception):
    """Why no advice is possible."""


def _size(x: torch.Tensor) -> float:
    return float(x.double().pow(2).sum())


def _by_step(steps: np.ndarray, values: np.ndarray, last: int) -> np.ndarray:
    """Values looked up by step; NaN where nothing was recorded."""
    v = np.full(last + 1, np.nan)
    keep = steps <= last
    v[steps[keep]] = values[keep]
    return v


# ---------------------------------------------------------------- numbers, no judgement


def _tensor_row(p, q, was: dict, now: dict, group: dict, steps: np.ndarray, grad, update) -> dict:
    """One tensor from snapshot a (p, was) to snapshot b (q, now)."""
    count, row = p.numel(), {}
    g = None if grad is None else grad[steps]
    complete = g is not None and len(g) > 0 and np.isfinite(g).all()
    if "step" in was and "step" in now:
        gone = float(now["step"]) - float(was["step"])
        # A tensor without a gradient in some step does not count that step.
        row["steps"] = gone - len(steps) if complete else max(0.0, -gone, gone - len(steps))
        row["count"] = float(now["step"])
    if "exp_avg_sq" in was and "exp_avg_sq" in now and "betas" in group:
        row["v"], row["m"] = _size(now["exp_avg_sq"].sqrt()), _size(now["exp_avg"])
        coupled = group.get("weight_decay") and not group.get("decoupled_weight_decay")
        if complete and not coupled:
            (b1, b2), n = group["betas"], len(steps)
            size, ages = g**2 * count, np.arange(n - 1, -1, -1)
            row["v book"] = b2**n * _size(was["exp_avg_sq"].sqrt()) + (1 - b2) * float((b2**ages * size).sum())
            most = (1 - b1) * float((b1**ages * np.sqrt(size)).sum())
            row["m most"] = b1**n * math.sqrt(_size(was["exp_avg"])) + most
    d = (q.double() - p.double()).abs()
    row["moved"], row["farthest"] = math.sqrt(float(d.pow(2).sum())), float(d.max()) if count else 0.0
    row["size"], row["numbers"] = math.sqrt(_size(q)), count
    u = np.zeros(0) if update is None else update[steps]
    u = u[np.isfinite(u)]
    if len(u) >= 5:
        row["path"] = float(u.mean()) * math.sqrt(count) * len(steps)
    return row


def _between(run: Run, old: dict, new: dict, a: int, b: int, series: dict) -> dict:
    skipped = set(run.amp_skipped_steps().tolist())
    steps = np.array([s for s in range(a + 1, b + 1) if s not in skipped], int)
    names, out = new["optimizer_params"][0], {}
    was, now = old["optimizers"][0], new["optimizers"][0]
    groups = [g for g in now["param_groups"] for _ in g["params"]]
    for i, name in enumerate(names):
        p, q = old["model"].get(name), new["model"].get(name)
        if p is None or q is None or p.shape != q.shape:
            continue
        state = was["state"].get(i, {}), now["state"].get(i, {})
        out[name] = _tensor_row(p, q, *state, groups[i], steps, series["grad"].get(name), series["update"].get(name))
    return {"from": a, "tensors": out}


def _look(model: nn.Module, batches: list, loss_fn: Callable) -> dict:
    """The network of one snapshot on the examples: loss, silent units and variety before each layer."""
    layers = [m for m in model.modules() if isinstance(m, (nn.Linear, nn.modules.conv._ConvNd))][1:]
    seen: dict[int, list] = {}

    def keep(i: int):
        def hook(module, args):
            if args and isinstance(args[0], torch.Tensor):
                dim = -1 if isinstance(module, nn.Linear) else 1
                x = args[0].detach().float().movedim(dim, -1)
                seen.setdefault(i, []).append(x.reshape(-1, x.shape[-1]).nan_to_num(0, 0, 0).clamp(-1e6, 1e6))

        return hook

    handles = [m.register_forward_pre_hook(keep(i)) for i, m in enumerate(layers)]
    try:
        with torch.no_grad():
            losses = [float(loss_fn(model, batch)) for batch in batches]
    finally:
        for h in handles:
            h.remove()
    flat, variety = [], []
    for i in range(len(layers)):
        if i not in seen:
            continue
        x = torch.cat(seen[i])
        x = x - x.mean(0)
        c = x.T @ x / len(x)
        flat.append(float((c.diagonal() < 1e-8).float().mean()))
        directions = float(c.trace() ** 2 / c.pow(2).sum().clamp_min(1e-30))
        variety.append(math.log10(max(directions, 1e-12)))
    return {"loss": sum(losses) / len(losses), "flat": flat, "variety": variety}


def _finite(snap: dict) -> bool:
    tensors = [*snap["model"].values()]
    tensors += [t for o in snap["optimizers"] for st in o["state"].values() for t in st.values()]
    return all(bool(t.isfinite().all()) for t in tensors if isinstance(t, torch.Tensor) and t.is_floating_point())


def _measure(run: Run, held: list[int], load: Callable, model, batches: list, loss_fn) -> dict:
    last = held[-1]
    series: dict[str, dict] = {"grad": {}, "update": {}}
    for kind in series:
        for t in run.tensors_of_kind(kind):
            series[kind][t.name] = _by_step(*run.series(t.id, "rms"), last)
    record = {k: _by_step(*run.scalar(k), last) for k in ("loss", "grad_norm", "lr")}
    acts = run.tensors_of_kind("act")
    for t in acts[:1]:
        for stat in ("mean", "rms"):
            record[f"{t.name}|{stat}"] = _by_step(*run.series(t.id, stat), last)
    out: dict[str, Any] = {"held": held, "record": record, "intervals": {}, "looks": {}, "finite": {}}
    out["first act"] = acts[0].name if acts else None
    old, a = None, None
    for c in held:
        snap = load(c)
        out["finite"][c] = _finite(snap)
        if model is not None:
            model.load_state_dict(snap["model"])
            out["looks"][c] = _look(model, batches, loss_fn)
        if old is not None:
            out["intervals"][c] = _between(run, old, snap, a, c, series)
        old, a = snap, c
    return out


def _shares(old: dict, new: dict, gone: int) -> list[float]:
    """How large Adam's next steps are with the new memory, against the old one, now and later.

    Both the squares and the step count decide that. What is wrong with them fades by beta2 a step.
    """
    was, now = old["optimizers"][0], new["optimizers"][0]
    groups = [g for g in now["param_groups"] for _ in g["params"]]
    total, numbers = np.zeros(len(AHEAD)), 0

    def factor(t: float, b1: float, b2: float) -> float:
        t = max(t, 1.0)
        return math.sqrt(1 - b2**t) / (1 - b1**t)

    for i, g in enumerate(groups):
        x, y = was["state"].get(i, {}), now["state"].get(i, {})
        if "exp_avg_sq" not in x or "exp_avg_sq" not in y:
            continue
        b1, b2 = g["betas"]
        ratio = y["exp_avg_sq"].double() / x["exp_avg_sq"].double().clamp_min(1e-24) - 1
        for k, ahead in enumerate(AHEAD):
            size = (1 + ratio * b2**ahead).clamp_min(1.0).rsqrt()
            counted = factor(float(y["step"]) + ahead, b1, b2)
            usual = factor(float(x["step"]) + gone + ahead, b1, b2)
            total[k] += float(size.sum()) * min(1.0, counted / usual)
        numbers += ratio.numel()
    return (total / max(numbers, 1)).tolist()


# ---------------------------------------------------------------- judgement


def _jump(v: np.ndarray, a: int, b: int, back: int = 100, falls: bool = False) -> tuple[float, int | None]:
    """The largest rise after snapshot a, up to b, in spreads of the steps before it, and where.

    A spread is at least 3% of the average: clipped gradients can all be the same.
    """
    most, where = 0.0, None
    for s in range(max(a + 1, back), b + 1):
        before = v[s - back : s]
        if not np.isfinite(before).all():
            continue
        if not math.isfinite(v[s]):
            return math.inf, s
        rise = v[s] - before.mean()
        z = (abs(rise) if falls else rise) / (max(before.std(), 0.03 * abs(before.mean())) + 1e-12)
        if z > most:
            most, where = float(z), s
    return most, where


def _apart(x: float, y: float) -> float:
    if not (math.isfinite(x) and math.isfinite(y)):
        return math.inf
    return math.log10(max(x, 1e-300) / max(y, 1e-300))


def _signs(numbers: dict, b: int) -> dict[str, tuple[float, Any]]:
    """Every sign for the stretch that ends with snapshot b: its size and where. Missing: not checked."""
    part, record = numbers["intervals"][b], numbers["record"]
    a, rows, out = part["from"], part["tensors"], {}

    def worst(sign: str, value: Callable) -> None:
        found = [(v, name) for name, row in rows.items() if (v := value(row)) is not None]
        if found:
            out[sign] = max(found, key=lambda x: x[0])

    worst("adam squares", lambda r: abs(_apart(r["v"], r["v book"])) if "v book" in r else None)
    worst("adam average", lambda r: _apart(math.sqrt(r["m"]), r["m most"]) if "m most" in r else None)
    worst("adam steps", lambda r: abs(r["steps"]) if "steps" in r else None)
    worst("weights moved", lambda r: _ratio(r["moved"], r["path"]) if "path" in r else None)
    lr = record["lr"][a + 1 : b + 1]
    if np.isfinite(lr).all() and lr.sum() > 0:
        worst("farthest weight", lambda r: _ratio(r["farthest"], float(lr.sum())))
        peak = int(lr.argmax())
        out["learning rate"] = _ratio(float(lr[peak]), max(record["lr"][a], lr[-1])), a + 1 + peak
    names = [("loss jump", "loss"), ("gradient jump", "grad_norm")]
    names += [("input jump", f"{numbers['first act']}|{stat}") for stat in ("mean", "rms")]
    for sign, key in names:
        if key in record and np.isfinite(record[key][: b + 1]).any() and a >= 100:
            found = _jump(record[key], a, b, falls=sign == "input jump")
            out[sign] = max(found, out.get(sign, (0.0, None)), key=lambda x: x[0])
    if b in numbers["looks"]:
        old, new = numbers["looks"][a], numbers["looks"][b]
        ok = math.isfinite(new["loss"])
        out["loss on examples"] = (new["loss"] / max(old["loss"], 1e-9) - 1 if ok else math.inf), None
        if new["flat"]:
            out["silent units"] = max(y - x for x, y in zip(old["flat"], new["flat"], strict=True)), None
            out["variety"] = max(x - y for x, y in zip(old["variety"], new["variety"], strict=True)), None
    return out


def _ratio(x: float, y: float) -> float:
    return x / max(y, 1e-30) if math.isfinite(x) and math.isfinite(y) else math.inf


def _find_break(numbers: dict) -> tuple[int | None, dict[int, dict]]:
    """The newest snapshot from before the clearest break, and all signs."""
    held, signs = numbers["held"], {b: _signs(numbers, b) for b in numbers["intervals"]}
    clear = {b: max((v / LIMITS[k] for k, (v, _) in s.items()), default=0.0) for b, s in signs.items()}
    clear |= {b: math.inf for b in clear if not numbers["finite"][b]}
    broken = [b for b in clear if clear[b] > 1]
    if not broken:
        return None, signs
    b = max(broken, key=lambda c: (min(clear[c], 1e6), -c))
    # If the stretch before it is odd too, the fault began there.
    while (a := numbers["intervals"][b]["from"]) in broken:
        b = a
    return held[held.index(b) - 1], signs


# What damage costs. SILENT and VARIETY are steps for a whole layer, MOST is the limit, the others are factors.
MEMORY, LAG, SILENT, VARIETY, MOST = 0.8, 0.8, 1000.0, 1000.0, 2500.0
DROPPED, FALLING = 1.2, 2.5  # if the learning rate has dropped, or is falling now
FLATTEST, NOISE = 0.1, 0.02  # the flattest course of the loss, and what is within its noise (natural log)


def _lag(numbers: dict, clean: int) -> float | None:
    """How many steps the loss is behind its own course from before the break; negative: ahead of it.

    The course: loss ~ step ** -slope, from the training losses before the break.
    """
    last, train = numbers["held"][-1], numbers["record"]["loss"]
    t = np.arange(max(1, int(0.3 * clean)), clean + 1)
    if len(t) < 100 or not np.isfinite(train[t]).all() or train[t].min() <= 0:
        return None
    slope = -float(np.polyfit(np.log(t), np.log(train[t]), 1)[0])
    if numbers["looks"]:
        old, new = numbers["looks"][clean]["loss"], numbers["looks"][last]["loss"]
    else:
        old, new = train[clean - 49 : clean + 1].mean(), train[last - 49 : last + 1].mean()
    if not math.isfinite(new):
        return MOST
    if min(old, new) <= 0:
        return None
    gap = math.log(new / old) + max(slope, 0.0) * math.log(last / clean)
    gap = math.copysign(max(0.0, abs(gap) - NOISE), gap)
    return min(MOST, last * math.expm1(min(20.0, gap / max(slope, FLATTEST))))


def _damage(numbers: dict, clean: int, shares: dict[int, list[float]], usual: float) -> dict[str, float]:
    """What the damage that is left in the newest snapshot costs, in steps.

    ``shares``: see :func:`_shares`, for each snapshot after the break. ``usual``: how much smaller
    Adam's steps got in as many steps before the break, when nothing was wrong.
    """
    held, looks, lr, parts = numbers["held"], numbers["looks"], numbers["record"]["lr"], {}
    last = held[-1]
    since = sum((b - a) * (1 - shares[b][0]) for a, b in itertools.pairwise(held) if a >= clean)
    points = zip(AHEAD, shares[last], strict=True)
    ahead = sum((q - p) * (2 - x - y) / 2 for (p, x), (q, y) in itertools.pairwise(points))
    parts["adam memory"] = MEMORY * max(0.0, since + ahead - usual * ((last - clean) / 2 + 865))
    if (lag := _lag(numbers, clean)) is not None:
        parts["loss behind"] = LAG * lag
    if looks and looks[last]["flat"]:
        old, new = looks[clean], looks[last]
        parts["silent units"] = SILENT * max(0.0, *(y - x for x, y in zip(old["flat"], new["flat"], strict=True)))
        lost = (x - y - 0.03 for x, y in zip(old["variety"], new["variety"], strict=True))
        parts["variety"] = VARIETY * max(0.0, *lost)
    if np.isfinite(lr[[clean, last - 50, last]]).all():  # steps that come later move the weights less
        dropped = lr[last] < 0.95 * lr[: clean + 1].max()
        factor = FALLING if lr[last] < 0.99 * lr[last - 50] else DROPPED if dropped else 1.0
        parts = {k: factor * v for k, v in parts.items()}
    return parts


# ---------------------------------------------------------------- the report


def _loader(run: Run, trust: bool) -> Callable[[int], dict]:
    def load(step: int) -> dict:
        try:
            snap = safe_load(run.snapshot_path(step), trust=trust)
            if snap.get("frozen_base"):
                raise CannotTell("some weights are frozen; this check was only tested where all are trained")
            missing = {"model", "optimizers", "optimizer_params"} - snap.keys()
        except CannotTell:
            raise
        except Exception as e:  # torch.load has no error of its own for a damaged file
            raise CannotTell(f"the snapshot of step {step} cannot be read ({type(e).__name__})") from e
        if missing:
            raise CannotTell(f"the snapshot of step {step} has no {', '.join(sorted(missing))}")
        if len(snap["optimizers"]) != 1:
            raise CannotTell(f"{len(snap['optimizers'])} optimizers; this check was only tested with one")
        return snap

    return load


def _open(run: Run | str | Path) -> Run:
    path = run.path if isinstance(run, Run) else Path(run)
    if (path / "meta.json").exists() and live(path) is not None:
        raise CannotTell("the run is still going on")
    run = run.full if isinstance(run, Run) else Run(path)
    held = run.snapshots()
    noted = {int(e["step"]) for e in run.events if e.get("type") == "snapshot"}
    if len(held) < 2:
        raise CannotTell(f"{len(held)} snapshot(s); at least 2 are needed (see keep_snapshots in inspect())")
    gone = sorted(s for s in noted - set(held) if s > held[0])
    if gone:
        raise CannotTell(f"snapshots are missing: {', '.join(map(str, gone))}")
    return run


def _own_copy(model: nn.Module, first: dict) -> nn.Module:
    """A copy to look at the snapshots with. The model itself is never touched."""
    from neuralsurgeon.recorder import current

    if current() is not None:
        raise CannotTell("a recording is going on; it would record the examples too")
    if not all(p.requires_grad for p in model.parameters()):
        raise CannotTell("some weights are frozen; this check was only tested where all are trained")
    copied = copy.deepcopy(model).eval()
    try:
        copied.load_state_dict(first["model"])
    except RuntimeError as e:
        raise CannotTell("the model does not fit the snapshots") from e
    return copied


def check_snapshots(
    run: Run | str | Path,
    model: nn.Module | None = None,
    batches: Iterable | None = None,
    loss_fn: Callable[[nn.Module, Any], torch.Tensor] | None = None,
    *,
    trust: bool = False,
) -> SnapshotReport:
    """Experimental: which stored snapshot is the newest that is safe to go back to?

    With the run alone it checks the books of Adam and AdamW and looks for jumps. With `model`,
    `batches` (examples, best not from the training data) and ``loss_fn(model, batch)`` it also
    looks at each snapshot's loss and layers, on a copy of the model. It only reports: your model,
    the run and the random state stay as they are.

    Record with ``profile="standard"`` or ``"full"``, and with `keep_snapshots` high enough: it
    looks back no further than the oldest snapshot. It cannot see a fault that began before that
    one, and a fault that goes on makes every estimate worthless. Tested on small networks with
    invented faults only.
    """
    report = SnapshotReport(run=str(run.path if isinstance(run, Run) else run))
    given = [x is not None for x in (model, batches, loss_fn)]
    if any(given) and not all(given):
        raise ValueError("give model, batches and loss_fn together")
    rng = capture_rng_state()
    try:
        _fill(report, _open(run), model, list(batches) if batches is not None else [], loss_fn, trust)
    except CannotTell as e:
        report.reason = str(e)
        report.snapshots = [s | {"verdict": "cannot tell"} for s in report.snapshots]
    finally:
        restore_rng_state(rng)
    return report


def _fill(report: SnapshotReport, run: Run, model, batches: list, loss_fn, trust: bool) -> None:
    held, load = run.snapshots(), _loader(run, trust)
    report.snapshots = [{"step": c, "verdict": "cannot tell", "signs": []} for c in held]
    first = load(held[0])
    if model is not None and not batches:
        raise CannotTell("no examples were given")
    numbers = _measure(run, held, load, _own_copy(model, first) if model is not None else None, batches, loss_fn)
    clean, signs = _find_break(numbers)
    seen = {k for s in signs.values() for k in s}
    for sign in LIMITS:
        if sign not in seen or any(sign not in s for b, s in signs.items() if b >= held[0] + 200):
            report.not_checked[sign] = _why(sign, model is not None)
    for entry in report.snapshots:
        entry["signs"] = [
            {"sign": k, "value": v, "limit": LIMITS[k], "where": where}
            for k, (v, where) in signs.get(entry["step"], {}).items()
            if v > LIMITS[k]
        ]
        entry["finite"] = numbers["finite"][entry["step"]]
    state = first["optimizers"][0]["state"]
    if not state or not all("exp_avg_sq" in st and "step" in st for st in state.values()):
        raise CannotTell("the optimizer is not Adam or AdamW; this check was only tested with them")
    if not numbers["finite"][held[0]]:
        raise CannotTell("already the oldest snapshot holds numbers that are not finite")
    last = held[-1]
    if clean is None:
        for entry in report.snapshots:
            entry["verdict"] = "no break found"
        report.advice = "go on"
        return
    by = held[held.index(clean) + 1]
    for entry in report.snapshots:
        entry["verdict"] = "before the break" if entry["step"] <= clean else "after the break"
    clear = max((v / LIMITS[k] for k, (v, _) in signs[by].items()), default=math.inf)
    report.before_break = clean
    report.break_ = {"after": clean, "by": by, "times_the_limit": clear}
    parts = _damage(numbers, clean, *_memory(load, held, clean)) if numbers["finite"][last] else {}
    steps = min(MOST, max(0.0, sum(parts.values()))) if numbers["finite"][last] else MOST
    back = steps > last - clean
    report.damage = {
        "estimate": True,
        "steps": round(steps),
        "parts": {k: round(v) for k, v in parts.items()},
        "steps_thrown_away": last - clean,
    }
    report.advice, report.go_back_to = ("go back", clean) if back else ("go on", None)


def _why(sign: str, looked: bool) -> str:
    if sign in ("loss on examples", "silent units", "variety"):
        return "no layers to look at" if looked else "no model and examples given"
    if sign in ("adam squares", "adam average"):
        return "needs Adam or AdamW without coupled weight decay, and every gradient recorded (profile='standard')"
    return "not recorded often enough"


def _memory(load: Callable, held: list[int], clean: int) -> tuple[dict[int, list[float]], float]:
    """The shares of Adam's steps after the break, and how much they shrank before it in as many steps."""
    old, usual = load(clean), 0.0
    if clean > held[0]:
        far = [c for c in held if clean - c >= held[-1] - clean]
        c = max(far) if far else held[0]
        share = _shares(load(c), old, clean - c)[0]
        # Adam's steps shrink fastest early in a run, so an early stretch says too much about a later one
        usual = 1 - share ** min(1.0, math.log(held[-1] / clean) / math.log(clean / max(c, 1)))
    return {b: _shares(old, load(b), b - clean) for b in held if b > clean}, usual
