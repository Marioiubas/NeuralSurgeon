"""ANR-2: the examination. Numbers that describe one state of a run, without judging it."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from anr1 import student

WORST = 12.0  # stands for "not a number" and for everything larger


def log10(v: float) -> float:
    return max(-WORST, min(WORST, math.log10(v))) if math.isfinite(v) and v > 0 else (-WORST if v == 0 else WORST)


def examine(state: tuple, step: int, exam: tuple) -> dict:
    """`state` = (weights, Adam's memory). All sizes are logarithms to base 10."""
    weights, memory = state
    x, y = exam
    net = student(0)
    net.load_state_dict(weights)
    out = {}
    with torch.no_grad():
        h, silent = x, []
        for i, layer in enumerate(net):
            h = layer(h)
            if i % 2:
                silent.append(1 - (h > 0).any(0).float().mean().item())
        loss = F.cross_entropy(h, y).item()
    out["loss"] = min(loss, WORST) if math.isfinite(loss) else WORST
    out |= {f"silent{i}": v for i, v in enumerate(silent)}
    params = list(net.parameters())
    squares = [torch.zeros_like(p) for p in params]
    for k in range(8):  # gradients of eight batches as large as those of the training
        grads = torch.autograd.grad(F.cross_entropy(net(x[64 * k : 64 * k + 64]), y[64 * k : 64 * k + 64]), params)
        for s, g in zip(squares, grads, strict=True):
            s += g.pow(2) / 8
    for i in range(4):
        weight = params[2 * i].detach()
        out[f"weight{i}"] = log10(weight.pow(2).mean().sqrt().item())
        out[f"largest{i}"] = log10(weight.abs().max().item())
        out[f"bias{i}"] = log10(params[2 * i + 1].detach().abs().max().item())
        st = memory["state"].get(2 * i)
        if st is None:
            out |= {f"size{i}": -WORST, f"direction{i}": -WORST, f"age{i}": -WORST}
            continue
        n, square = float(st["step"]), squares[2 * i].mean().item()
        v = st["exp_avg_sq"].mean().item() / max(1 - 0.999**n, 1e-9)
        out[f"size{i}"] = log10(v / square) if square else WORST
        out[f"direction{i}"] = log10(st["exp_avg"].pow(2).mean().item() / square) if square else WORST
        out[f"age{i}"] = log10(max(n, 0.1) / max(step, 1))
    return out
