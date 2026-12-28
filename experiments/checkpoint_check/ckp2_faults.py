"""CKP-2: what a fault is, and the 32 kinds known from ANR-1, ANR-2 and CKP-1 (practice only).

A kind of fault is a subclass of Fault. It acts on `length` training steps in a row. In each
of them, in this order: `batch` may change the examples, `before` may change the network, the
optimizer or the learning rate of the step, then the loss and the gradients are computed,
`gradients` may change them, then they are clipped (in half of the worlds), then Adam does its
step. It has to work in every world of three families:

- connected: x is (n, inputs) with numbers, y is (n,)
- convolution: x is (n, 1, 8, 8) with numbers, y is (n,)
- transformer: x is (n, 16) with symbols 0 to classes-1 (integers), y is (n, 16), the next symbols
"""

from __future__ import annotations

import itertools
import math

import torch
from torch import nn


class Fault:
    name = ""
    group = ""  # "data", "weights", "optimizer" or "step"
    strengths: tuple = ()  # three, from weak to strong
    length = 1  # steps; at most 50

    def batch(self, x: torch.Tensor, y: torch.Tensor, classes: int, strength, g: torch.Generator):
        """A batch of examples and their classes 0 to classes-1. Return both, new or unchanged."""
        return x, y

    def before(self, model: nn.Module, opt: torch.optim.Optimizer, lr: float, strength, g) -> float:
        """May change `model` and `opt` in place. Returns the learning rate for this step only."""
        return lr

    def gradients(self, model: nn.Module, strength, g: torch.Generator) -> None:
        """May change the p.grad of the parameters in place."""


def layers(model: nn.Module) -> list:
    """All linear and convolutional layers, from the inputs to the outputs. All have a bias."""
    return [m for m in model.modules() if isinstance(m, (nn.Linear, nn.Conv2d))]


def hidden(model: nn.Module) -> list:
    """Those of them that an activation function follows. Row i of weight and bias belongs to unit i."""
    out = []
    for a, b in itertools.pairwise(model.modules()):
        if isinstance(a, (nn.Linear, nn.Conv2d)) and isinstance(b, (nn.ReLU, nn.GELU, nn.Tanh)):
            out.append(a)
    return out


def symbols(x: torch.Tensor) -> bool:
    return not x.is_floating_point()


def some(n: int, share: float, g: torch.Generator) -> torch.Tensor:
    return torch.randperm(n, generator=g)[: max(1, round(share * n))]


def hit(x: torch.Tensor, share: float, g: torch.Generator) -> torch.Tensor:
    return torch.rand(x.shape, generator=g) < share


class Spike(Fault):
    name, group, strengths, length = "spike", "step", (10, 30, 100), 5

    def before(self, model, opt, lr, strength, g):
        return lr * strength


class WrongScale(Fault):
    """Inputs far too large; symbols: a share of them any other symbol."""

    name, group, strengths, length = "data", "data", (5, 15, 50), 20

    def batch(self, x, y, classes, strength, g):
        if symbols(x):
            return torch.where(hit(x, strength**0.5 / 7.1, g), torch.randint(0, classes, x.shape, generator=g), x), y
        return x * strength, y


class DeadUnits(Fault):
    name, group, strengths = "units", "weights", (0.2, 0.35, 0.5)

    def before(self, model, opt, lr, strength, g):
        for layer in hidden(model):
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
        return x, torch.where(hit(y, strength, g), (y + 1) % classes, y)


class MissingCode(Fault):
    """Missing inputs written as -999; symbols: as symbol 0."""

    name, group, strengths, length = "missing_code", "data", (0.002, 0.02, 0.2), 30

    def batch(self, x, y, classes, strength, g):
        if symbols(x):
            return torch.where(hit(x, 5 * strength, g), 0, x), y
        return torch.where(hit(x, strength, g), torch.full_like(x, -999.0), x), y


class HugeWeights(Fault):
    name, group, strengths = "huge_weights", "weights", (1, 4, 16)

    def before(self, model, opt, lr, strength, g):
        for layer in hidden(model):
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
        for layer in hidden(model):
            rows = some(len(layer.bias), strength, g)
            for p in (layer.weight, layer.bias):
                p[rows] = p[rows[0]].clone()
        return lr


class MissingMean(Fault):
    """Inputs not centred; symbols: all counted on by `strength`."""

    name, group, strengths, length = "missing_mean", "data", (1, 3, 10), 30

    def batch(self, x, y, classes, strength, g):
        return ((x + strength) % classes if symbols(x) else x + strength), y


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
            at = hit(p, strength, g)
            opt.state[p]["exp_avg"][at] = p[at]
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
            w.copy_(torch.where(hit(w, strength, g), w.abs(), w))
        return lr


class MissingLogarithm(Fault):
    """Inputs as exponentials; symbols: only `classes / 2 ** strength` of them are left."""

    name, group, strengths, length = "missing_logarithm", "data", (1.0, 2.0, 4.0), 30

    def batch(self, x, y, classes, strength, g):
        return (x // int(2**strength) if symbols(x) else torch.exp(strength * x)), y


class GarbageMomentum(Fault):
    name, group, strengths = "garbage_momentum", "optimizer", (0.0001, 0.001, 0.01)

    def before(self, model, opt, lr, strength, g):
        for p in model.parameters():
            opt.state[p]["exp_avg"].copy_(torch.randn(p.shape, generator=g) * strength)
        return lr


class ShuffledUnits(Fault):
    name, group, strengths = "shuffled_units", "weights", (0.1, 0.35, 1.0)

    def before(self, model, opt, lr, strength, g):
        for layer in hidden(model):
            to = some(len(layer.bias), max(strength, 2 / len(layer.bias)), g)
            for p in (layer.weight, layer.bias):
                p[to] = p[to.roll(1)].clone()
        return lr


class LabelLeak(Fault):
    """The last input holds the class; symbols: a share of them the one that is asked for."""

    name, group, strengths, length = "label_leak", "data", (1.0, 10.0, 100.0), 50

    def batch(self, x, y, classes, strength, g):
        if symbols(x):
            return torch.where(hit(x, strength**0.5 / 10, g), y, x), y
        flat = x.flatten(1).clone()
        flat[:, -1] = strength * y.to(x.dtype)
        return flat.view_as(x), y


class LostFriction(Fault):
    name, group, strengths, length = "lost_friction", "optimizer", (1.0, 1.05, 1.1), 50

    def before(self, model, opt, lr, strength, g):
        for st in opt.state.values():
            st["exp_avg"].mul_(strength / 0.9)
        return lr


class OffsetGradients(Fault):
    name, group, strengths, length = "offset_gradients", "step", (0.002, 0.02, 0.2), 30

    def gradients(self, model, strength, g):
        for p in model.parameters():
            p.grad.add_(strength)


class LowRank(Fault):
    name, group, strengths = "low_rank", "weights", (0.25, 0.7, 0.97)

    def before(self, model, opt, lr, strength, g):
        for layer in layers(model)[:-1]:
            w = layer.weight.flatten(1)
            u, s, v = torch.linalg.svd(w, full_matrices=False)
            keep = max(1, round((1 - strength) * len(s)))
            layer.weight.copy_(((u[:, :keep] * s[:keep]) @ v[:keep]).view_as(layer.weight))
        return lr


class RunningTotal(Fault):
    name, group, strengths, length = "running_total", "data", (0.1, 0.4, 1.0), 40

    def batch(self, x, y, classes, strength, g):
        flat = x.flatten(1)
        k = max(1, round(strength * flat.shape[1]))
        flat = torch.cat((flat[:, :k].cumsum(0), flat[:, k:]), 1).view_as(x)
        return (flat % classes if symbols(x) else flat), y


class SwappedMoments(Fault):
    name, group, strengths = "swapped_moments", "optimizer", (0.1, 0.4, 1.0)

    def before(self, model, opt, lr, strength, g):
        for p in model.parameters():
            st = opt.state[p]
            at = hit(p, strength, g)
            first, second = st["exp_avg"].clone(), st["exp_avg_sq"].clone()
            st["exp_avg"].copy_(torch.where(at, second, first))
            st["exp_avg_sq"].copy_(torch.where(at, first.abs(), second))
        return lr


class UnscaledLoss(Fault):
    name, group, strengths, length = "unscaled_loss", "step", (8, 64, 1024), 4

    def gradients(self, model, strength, g):
        for p in model.parameters():
            p.grad.mul_(strength)


class SwappedColumns(Fault):
    name, group, strengths, length = "swapped_columns", "data", (0.25, 0.5, 1.0), 50

    def batch(self, x, y, classes, strength, g):
        flat = x.flatten(1)
        k = max(2, round(strength * flat.shape[1]))
        return torch.cat((flat[:, :k].roll(1, 1), flat[:, k:]), 1).view_as(x), y


class ResetLayers(Fault):
    name, group, strengths = "reset_layers", "weights", (1, 2, 3)

    def before(self, model, opt, lr, strength, g):
        for layer in layers(model)[-strength:]:
            bound = 1 / math.sqrt(layer.weight[0].numel())
            for p in (layer.weight, layer.bias):
                p.copy_((2 * torch.rand(p.shape, generator=g) - 1) * bound)
        return lr


class OneBitGradients(Fault):
    name, group, strengths, length = "one_bit_gradients", "step", (0.001, 0.03, 1.0), 20

    def gradients(self, model, strength, g):
        for p in model.parameters():
            p.grad.copy_(torch.where(p.grad < 0, -strength, strength))


class RestartedCounter(Fault):
    name, group, strengths = "restarted_counter", "optimizer", (0.5, 0.1, 0.01)

    def before(self, model, opt, lr, strength, g):
        for st in opt.state.values():
            st["step"].copy_(torch.floor(st["step"] * strength))
        return lr


class ShrunkWeights(Fault):
    name, group, strengths = "shrunk_weights", "weights", (0.8, 0.5, 0.2)

    def before(self, model, opt, lr, strength, g):
        for p in model.parameters():
            p.mul_(strength)
        return lr


class RowNumbers(Fault):
    """The first input holds the place of the example in its batch; symbols: a share of the places do."""

    name, group, strengths, length = "row_numbers", "data", (0.1, 1.0, 10.0), 30

    def batch(self, x, y, classes, strength, g):
        rows = torch.arange(1, len(x) + 1)
        if symbols(x):
            k = {0.1: 1, 1.0: 4, 10.0: 12}[strength]
            return torch.cat(((rows % classes)[:, None].expand(-1, k), x[:, k:]), 1), y
        flat = x.flatten(1).clone()
        flat[:, 0] = strength * rows
        return flat.view_as(x), y


# Half to build, half for the gate: from each group every second one.
BUILD = (
    *(Spike(), WrongScale(), DeadUnits(), BlownMemory(), ShiftedClasses(), ReversedGradients()),
    *(CoarseWeights(), BlownMomentum(), MissingMean(), OffsetGradients(), LowRank(), SwappedMoments()),
    *(SwappedColumns(), UnscaledLoss(), ResetLayers(), WeightsAsMomentum()),
)
GATE = (
    *(MissingCode(), HugeWeights(), RestartedCounter(), NoisyGradients(), LabelLeak(), ClonedUnits()),
    *(LostFriction(), HugeDecay(), RunningTotal(), ShuffledUnits(), GarbageMomentum(), OneBitGradients()),
    *(MissingLogarithm(), LostSigns(), ShrunkWeights(), RowNumbers()),
)
