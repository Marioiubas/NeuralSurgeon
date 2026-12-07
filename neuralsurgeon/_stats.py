"""On-device tensor statistics.

Every function here returns small tensors that stay on the tensor's device.
The recorder stacks them and moves them to the host with a single copy per
step, so instrumenting a model never forces a sync per tensor.
"""

from __future__ import annotations

import math

import numpy as np
import torch

# Order of the columns in a stats vector. Columns that don't apply to a
# tensor kind are NaN (for example, dead_frac only applies to ReLU-like outputs).
STAT_NAMES = (
    "mean",
    "std",
    "rms",
    "absmax",
    "frac_zero",
    "frac_nonfinite",
    "dead_frac",
    "sat_frac",
    "update_ratio",
    "eps_frac",
)
NSTATS = len(STAT_NAMES)
IDX = {name: i for i, name in enumerate(STAT_NAMES)}


# Histogram of log10(|x|) over a fixed range, so histograms of different
# tensors and different steps are comparable. Bin 0 also counts exact zeros
# and underflow; the last bin counts overflow.
HIST_BINS = 32
HIST_LO = -12.0
HIST_HI = 4.0

_ACT_DEAD = ("ReLU", "ReLU6", "GELU", "SiLU", "Mish", "Softplus")
_ACT_SAT = {"Sigmoid": "sigmoid", "Tanh": "tanh", "Hardtanh": "tanh", "Softsign": "tanh"}


def dead_kind(module: torch.nn.Module) -> bool:
    return type(module).__name__ in _ACT_DEAD


def sat_kind(module: torch.nn.Module) -> str | None:
    return _ACT_SAT.get(type(module).__name__)


# Raw per-tensor reductions computed on the device. Derived stats (mean, std,
# fractions) are computed on the host from these, which keeps the device work
# to a handful of fused reductions per tensor and makes combining micro-batches
# exact (sums add up, maxima take the max).
RAW = ("sum", "sumsq", "min", "max", "nnz", "nnonfinite", "dead_frac", "sat_frac", "update_ratio", "eps_frac")
NRAW = len(RAW)
RAW_EXTRA = {"dead_frac": 6, "sat_frac": 7, "update_ratio": 8, "eps_frac": 9}

# Counting non-finite elements costs an extra pass over every tensor. By
# default only their presence is detected (from the sums and extrema, for
# free), and frac_nonfinite is 1.0 when a tensor contains any NaN/Inf.
EXACT_NONFINITE = False

_NAN_CACHE: dict = {}


def _nan(device) -> torch.Tensor:
    t = _NAN_CACHE.get(device)
    if t is None:
        t = _NAN_CACHE[device] = torch.tensor(float("nan"), device=device)
    return t


@torch.no_grad()
def raw(
    x: torch.Tensor, dead=None, sat=None, upd=None, eps=None, exact: bool | None = None, zeros: bool = True
) -> torch.Tensor:
    """Device vector of RAW reductions for one tensor (no host sync).

    ``exact``: count non-finite elements (one extra pass); None uses EXACT_NONFINITE.
    ``zeros``: count zeros for ``frac_zero``. ``count_nonzero`` is the most expensive
    reduction here on CPU; kinds that don't show the statistic skip it (NaN)."""
    if exact is None:
        exact = EXACT_NONFINITE
    x = x.detach()
    if x.numel() == 0:
        return torch.full((NRAW,), float("nan"), device=x.device)
    if not x.is_floating_point():
        x = x.float()
    nan = _nan(x.device)
    if x.dtype == torch.float32 and x.is_contiguous():
        xf = x.view(-1)
        sumsq = torch.dot(xf, xf)
    else:
        sumsq = torch.linalg.vector_norm(x, 2, dtype=torch.float32).square()
    try:
        mn, mx = torch.aminmax(x)
    except RuntimeError:  # no half-precision aminmax on CPU in older torch
        mn, mx = torch.aminmax(x.float())
    parts = [
        x.sum(dtype=torch.float32),
        sumsq,
        mn.float(),
        mx.float(),
        torch.count_nonzero(x).to(torch.float32) if zeros else nan,
        # x - x is NaN exactly where x is NaN/Inf
        torch.count_nonzero(x - x).to(torch.float32) if exact else nan,
        nan if dead is None else dead.float(),
        nan if sat is None else sat.float(),
        nan if upd is None else upd.float(),
        nan if eps is None else eps.float(),
    ]
    return torch.stack(parts)


def finalize(raws: np.ndarray, numel: np.ndarray) -> np.ndarray:
    """RAW rows (already combined per tensor) -> STAT_NAMES rows."""
    n = np.maximum(numel.astype(np.float64), 1.0)
    r = raws.astype(np.float64)
    out = np.full((len(r), NSTATS), np.nan, np.float64)
    with np.errstate(all="ignore"):
        mean = r[:, 0] / n
        msq = r[:, 1] / n
        out[:, IDX["mean"]] = mean
        out[:, IDX["rms"]] = np.sqrt(msq)
        out[:, IDX["std"]] = np.sqrt(np.maximum(msq - mean * mean, 0))
        out[:, IDX["absmax"]] = np.maximum(np.abs(r[:, 2]), np.abs(r[:, 3]))
        out[:, IDX["frac_zero"]] = 1.0 - r[:, 4] / n
        present = ~np.isfinite(r[:, :4]).all(axis=1)
        counted = np.isfinite(r[:, 5])
        out[:, IDX["frac_nonfinite"]] = np.where(counted, r[:, 5] / n, present.astype(np.float64))
        # stats derived from sums are meaningless once a NaN/Inf is in the tensor
        for k in ("mean", "rms", "std", "absmax"):
            out[present, IDX[k]] = np.nan
    for k, j in RAW_EXTRA.items():
        out[:, IDX[k]] = r[:, j]
    return out.astype(np.float32)


def combine(tids: np.ndarray, raws: np.ndarray, numel: np.ndarray):
    """Combine micro-batch rows that share a tensor id."""
    uniq, inv = np.unique(tids, return_inverse=True)
    if len(uniq) == len(tids):
        return tids, raws, numel
    k = len(uniq)
    out = np.zeros((k, NRAW), np.float64)
    n = np.zeros(k, np.float64)
    np.add.at(n, inv, numel)
    for j in (0, 1, 4, 5):
        np.add.at(out[:, j], inv, raws[:, j])
    mn = np.full(k, np.inf)
    np.minimum.at(mn, inv, raws[:, 2])
    mx = np.full(k, -np.inf)
    np.maximum.at(mx, inv, raws[:, 3])
    out[:, 2], out[:, 3] = mn, mx
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for j in RAW_EXTRA.values():
            col = np.full(k, np.nan)
            for i in range(k):
                v = raws[inv == i, j]
                v = v[np.isfinite(v)]
                if len(v):
                    col[i] = v.mean()
            out[:, j] = col
    return uniq, out, n


@torch.no_grad()
def dead_fraction(x: torch.Tensor, channel_dim: int) -> torch.Tensor:
    """Fraction of units that are never positive anywhere in the batch."""
    x = x.detach()
    if x.ndim < 2:
        return torch.tensor(float("nan"), device=x.device)
    c = channel_dim % x.ndim
    dims = [d for d in range(x.ndim) if d != c]
    # A unit is alive if its largest value is positive. amax is much faster than
    # (x > 0).any() on CPU, and needs no transposed copy for channels-first maps.
    # (A NaN anywhere in a unit makes it count as dead; non-finite values are
    # reported separately.)
    try:
        top = x.amax(dim=dims)
    except RuntimeError:  # no half-precision amax on CPU in older torch
        top = x.float().amax(dim=dims)
    return 1.0 - (top > 0).float().mean()


@torch.no_grad()
def saturated_fraction(x: torch.Tensor, kind: str) -> torch.Tensor:
    x = x.detach().float()
    if kind == "sigmoid":
        sat = (x < 0.01) | (x > 0.99)
    else:
        sat = x.abs() > 0.99
    return sat.float().mean()


@torch.no_grad()
def log_hist(x: torch.Tensor) -> torch.Tensor:
    xa = x.detach().float().reshape(-1).abs()
    xa = xa[torch.isfinite(xa)]
    lg = torch.log10(xa.clamp_min(10.0**HIST_LO))
    lg = lg.clamp(HIST_LO, HIST_HI - 1e-6)
    return torch.histc(lg, bins=HIST_BINS, min=HIST_LO, max=HIST_HI)


def hist_edges() -> list[float]:
    step = (HIST_HI - HIST_LO) / HIST_BINS
    return [HIST_LO + i * step for i in range(HIST_BINS + 1)]


_CHANNELS_FIRST = (
    torch.nn.modules.conv._ConvNd,
    torch.nn.modules.batchnorm._BatchNorm,
    torch.nn.modules.instancenorm._InstanceNorm,
    torch.nn.GroupNorm,
)
_CHANNELS_LAST = (torch.nn.Linear, torch.nn.Embedding, torch.nn.LayerNorm, torch.nn.MultiheadAttention)


def layout_of(module: torch.nn.Module | None) -> str | None:
    """'first' or 'last' if `module` fixes where the unit (channel) dim of its
    output is, None for layout-preserving modules (activations, dropout, ...)."""
    if isinstance(module, _CHANNELS_FIRST):
        return "first"
    if isinstance(module, _CHANNELS_LAST):
        return "last"
    return None


def channel_dim_for(module: torch.nn.Module, out: torch.Tensor, layout: str | None = None) -> int:
    """Which dim of `out` indexes units (channels) for dead-unit counting.

    An activation keeps the layout of its input, so callers pass `layout`, the
    `layout_of` the last layout-fixing module that ran before `module`: after a
    Conv or BatchNorm the units are dim 1 (N, C, ...), after a Linear they are
    the last dim (N, ..., features). With no such module seen, 4-D and larger
    tensors are taken to be image-like (N, C, H, W, ...)."""
    if out.ndim < 3:
        return -1
    lay = layout_of(module) or layout
    if lay == "first":
        return 1
    if lay == "last":
        return -1
    return 1 if out.ndim >= 4 else -1


def safe_log10(v: float) -> float:
    if v is None or not math.isfinite(v) or v <= 0:
        return float("nan")
    return math.log10(v)
