"""CKP-1: the examination of one checkpoint. Numbers only, no judgement."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from ckp1_world import network
from torch import nn

WORST = 12.0


def log10(v: float) -> float:
    return max(-WORST, min(WORST, math.log10(v))) if math.isfinite(v) and v > 0 else (-WORST if v == 0 else WORST)


def examine(state: tuple, settings: dict, exam: tuple, before: tuple | None) -> dict:
    """`state` = (weights, optimizer); `before` = the checkpoint a hundred steps older."""
    weights, memory = state
    x, y = exam
    net = network(settings)
    net.load_state_dict(weights)
    out: dict = {"finite": all(bool(p.isfinite().all()) for p in weights.values())}
    h, i = x, 0
    with torch.no_grad():
        for part in net:
            h = part(h)
            if not isinstance(part, nn.Linear):
                a = h.nan_to_num(0, 0, 0).clamp(-1e6, 1e6)
                a = a - a.mean(0)
                c = a.T @ a / len(a)
                out[f"flat{i}"] = (c.diagonal() < 1e-8).float().mean().item()  # units that always say the same
                out[f"variety{i}"] = log10((c.trace() ** 2 / c.pow(2).sum().clamp_min(1e-30)).item())
                i += 1
        loss = F.cross_entropy(h, y).item()
    out["loss"] = min(loss, 1e3) if math.isfinite(loss) else 1e3
    params, n = list(net.parameters()), settings["batch"]
    square = [torch.zeros_like(p) for p in params]
    k = min(16, len(x) // n)
    for j in range(k):
        grads = torch.autograd.grad(F.cross_entropy(net(x[n * j : n * j + n]), y[n * j : n * j + n]), params)
        for s, g in zip(square, grads, strict=True):
            s += g.pow(2) / k
    total = {"now": 0.0, "v": 0.0, "m": 0.0}
    slow = []
    for j, (p, s) in enumerate(zip(params, square, strict=True)):
        st = memory["state"][j]
        out["steps"] = float(st["step"])
        total["now"] += s.sum().item()
        total["v"] += st["exp_avg_sq"].sum().item()
        total["m"] += st["exp_avg"].pow(2).sum().item()
        slow.append((st["exp_avg_sq"].sqrt().sum() / s.sqrt().sum().clamp_min(1e-30)).item())
        if j % 2 == 0:
            i = j // 2
            out[f"weight{i}"] = log10(p.detach().pow(2).mean().sqrt().item())
            out[f"largest{i}"] = log10(p.detach().abs().max().item())
            out[f"size{i}"] = log10(st["exp_avg_sq"].sum().item() / max(s.sum().item(), 1e-30))
            if before:
                d = (p.detach() - before[0][f"{2 * i}.weight"]).abs()
                out[f"moved{i}"], out[f"farthest{i}"] = d.pow(2).mean().sqrt().item(), d.max().item()
    out |= {f"total_{k}": v if math.isfinite(v) else 1e30 for k, v in total.items()}
    out["slow"] = log10(sorted(slow)[len(slow) // 2])
    return out
