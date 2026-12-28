"""CKP-1: what a fault is, and the 18 kinds known from ANR-1 and ANR-2 (practice only).

A kind of fault is a subclass of Fault. It acts on `length` training steps in a row. In each
of them, in this order: `batch` may change the examples, `before` may change the network, the
optimizer or the learning rate of the step, then the loss and the gradients are computed,
`gradients` may change them, then Adam does its step. It has to work in every world: any
number of inputs, classes, layers and units, ReLU, GELU or tanh, Adam or AdamW.
"""

from __future__ import annotations

import torch
from torch import nn


class Fault:
    name = ""
    group = ""  # "data", "weights", "optimizer" or "step"
    strengths: tuple = ()  # three, from weak to strong
    length = 1  # steps; at most 50

    def batch(self, x: torch.Tensor, y: torch.Tensor, classes: int, strength, g: torch.Generator):
        """A batch of examples (rows of x) and their classes 0 to classes-1. Return both, new or unchanged."""
        return x, y

    def before(self, model: nn.Sequential, opt: torch.optim.Optimizer, lr: float, strength, g) -> float:
        """May change `model` and `opt` in place. Returns the learning rate for this step only."""
        return lr

    def gradients(self, model: nn.Sequential, strength, g: torch.Generator) -> None:
        """May change the p.grad of the parameters in place."""


def layers(model: nn.Sequential) -> list[nn.Linear]:
    """All layers with weights, from the inputs to the outputs. All but the last are hidden layers."""
    return [m for m in model if isinstance(m, nn.Linear)]


def some(n: int, share: float, g: torch.Generator) -> torch.Tensor:
    return torch.randperm(n, generator=g)[: max(1, round(share * n))]


class Spike(Fault):
    name, group, strengths, length = "spike", "step", (10, 30, 100), 5

    def before(self, model, opt, lr, strength, g):
        return lr * strength


class ScaledInputs(Fault):
    name, group, strengths, length = "data", "data", (5, 15, 50), 20

    def batch(self, x, y, classes, strength, g):
        return x * strength, y


class DeadUnits(Fault):
    name, group, strengths = "units", "weights", (0.2, 0.35, 0.5)

    def before(self, model, opt, lr, strength, g):
        for layer in layers(model)[:-1]:
            layer.bias[some(len(layer.bias), strength, g)] = -1000.0
        return lr


class BlownMemory(Fault):
    name, group, strengths = "memory", "optimizer", (10, 30, 100)

    def before(self, model, opt, lr, strength, g):
        for st in opt.state.values():
            st["exp_avg_sq"].mul_(strength)
        return lr


class CoarseWeights(Fault):
    name, group, strengths = "coarse_weights", "weights", (0.1, 0.2, 0.3)

    def before(self, model, opt, lr, strength, g):
        for p in model.parameters():
            p.copy_(torch.round(p / strength) * strength)
        return lr


class ShiftedClasses(Fault):
    name, group, strengths, length = "shifted_classes", "data", (0.5, 0.75, 1.0), 50

    def batch(self, x, y, classes, strength, g):
        return x, torch.where(torch.rand(y.shape, generator=g) < strength, (y + 1) % classes, y)


class MissingCode(Fault):
    name, group, strengths, length = "missing_code", "data", (0.002, 0.02, 0.2), 30

    def batch(self, x, y, classes, strength, g):
        return torch.where(torch.rand(x.shape, generator=g) < strength, torch.full_like(x, -999.0), x), y


class HugeWeights(Fault):
    name, group, strengths = "huge_weights", "weights", (1, 4, 16)

    def before(self, model, opt, lr, strength, g):
        for layer in layers(model)[:-1]:
            w = layer.weight.view(-1)
            w[torch.randperm(len(w), generator=g)[:strength]] *= 4096.0
        return lr


class ReversedGradients(Fault):
    name, group, strengths, length = "reversed_gradients", "step", (1, 8, 64), 15

    def gradients(self, model, strength, g):
        for p in model.parameters():
            p.grad.mul_(-strength)


class ClonedUnits(Fault):
    name, group, strengths = "cloned_units", "weights", (0.5, 0.8, 1.0)

    def before(self, model, opt, lr, strength, g):
        for layer in layers(model)[:-1]:
            rows = some(len(layer.bias), strength, g)
            for p in (layer.weight, layer.bias):
                p[rows] = p[rows[0]].clone()
        return lr


class MissingMean(Fault):
    name, group, strengths, length = "missing_mean", "data", (1, 3, 10), 30

    def batch(self, x, y, classes, strength, g):
        return x + strength, y


class BlownMomentum(Fault):
    name, group, strengths = "blown_momentum", "optimizer", (30, 150, 1000)

    def before(self, model, opt, lr, strength, g):
        for st in opt.state.values():
            st["exp_avg"].mul_(strength)
        return lr


class NoisyGradients(Fault):
    name, group, strengths, length = "noisy_gradients", "step", (1.0, 10.0, 100.0), 15

    def gradients(self, model, strength, g):
        for p in model.parameters():
            p.grad.add_(torch.randn(p.shape, generator=g), alpha=strength)


class WeightsAsMomentum(Fault):
    name, group, strengths = "weights_as_momentum", "optimizer", (0.01, 0.05, 0.25)

    def before(self, model, opt, lr, strength, g):
        for p in model.parameters():
            hit = torch.rand(p.shape, generator=g) < strength
            opt.state[p]["exp_avg"][hit] = p[hit]
        return lr


class HugeDecay(Fault):
    name, group, strengths, length = "huge_decay", "step", (0.1, 1.0, 10.0), 15

    def gradients(self, model, strength, g):
        for p in model.parameters():
            p.grad.add_(p, alpha=strength)


class LostSigns(Fault):
    name, group, strengths = "lost_signs", "weights", (0.1, 0.3, 1.0)

    def before(self, model, opt, lr, strength, g):
        for layer in layers(model):
            w = layer.weight
            w.copy_(torch.where(torch.rand(w.shape, generator=g) < strength, w.abs(), w))
        return lr


class MissingLogarithm(Fault):
    name, group, strengths, length = "missing_logarithm", "data", (1.0, 2.0, 4.0), 30

    def batch(self, x, y, classes, strength, g):
        return torch.exp(strength * x), y


class GarbageMomentum(Fault):
    name, group, strengths = "garbage_momentum", "optimizer", (0.0001, 0.001, 0.01)

    def before(self, model, opt, lr, strength, g):
        for p in model.parameters():
            opt.state[p]["exp_avg"].copy_(torch.randn(p.shape, generator=g) * strength)
        return lr


BUILD = (Spike(), ScaledInputs(), DeadUnits(), BlownMemory(), CoarseWeights(), ShiftedClasses())
GATE = (
    *(MissingCode(), HugeWeights(), BlownMomentum(), ReversedGradients(), ClonedUnits(), MissingLogarithm()),
    *(WeightsAsMomentum(), HugeDecay(), LostSigns(), MissingMean(), GarbageMomentum(), NoisyGradients()),
)
