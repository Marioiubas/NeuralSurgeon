"""CKP-1: 14 new kinds of faults in a training run. All randomness comes from `g`, nothing is remembered."""

from __future__ import annotations

import math

import torch
from ckp1_faults import Fault, layers, some


def moved(n: int, share: float, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """At least two of n places, and the same places moved on by one: every place gets another one's content."""
    rows = some(n, max(share, 2 / n), g)
    return rows, rows.roll(1)


class ShuffledUnits(Fault):
    """Some units of every hidden layer trade places (weights and bias), but the next layer does not know it.

    Imitates a checkpoint put together from several parts in the wrong order. All sizes stay as they were.
    """

    name, group, strengths = "shuffled_units", "weights", (0.1, 0.35, 1.0)

    def before(self, model, opt, lr, strength, g):
        for layer in layers(model)[:-1]:
            to, source = moved(len(layer.bias), strength, g)
            for p in (layer.weight, layer.bias):
                p[to] = p[source].clone()
        return lr


class LabelLeak(Fault):
    """The last input holds the number of the class, times `strength`, in place of its own value.

    Imitates a table in which the column with the answer was left among the inputs: the loss even looks good.
    """

    name, group, strengths, length = "label_leak", "data", (1.0, 10.0, 100.0), 50

    def batch(self, x, y, classes, strength, g):
        x = x.clone()
        x[:, -1] = strength * y.to(x.dtype)
        return x, y


class LostFriction(Fault):
    """During some steps, Adam's momentum does not fade: it keeps `strength` of its size per step (0.9 is usual).

    Imitates a schedule for the momentum that runs past its end: old gradients pile up and push on and on.
    """

    name, group, strengths, length = "lost_friction", "optimizer", (1.0, 1.05, 1.1), 50

    def before(self, model, opt, lr, strength, g):
        for st in opt.state.values():
            st["exp_avg"].mul_(strength / 0.9)
        return lr


class OffsetGradients(Fault):
    """The same constant is added to every gradient, so that all weights drift in one direction.

    Imitates gradients sent in a compressed form and unpacked with a wrong zero point.
    """

    name, group, strengths, length = "offset_gradients", "step", (0.002, 0.02, 0.2), 30

    def gradients(self, model, strength, g):
        for p in model.parameters():
            p.grad.add_(strength)


class LowRank(Fault):
    """Every hidden layer keeps only the strongest directions of its weights: 1 - strength of them.

    Imitates a compressed copy of the network (a cut singular value decomposition) loaded by mistake.
    """

    name, group, strengths = "low_rank", "weights", (0.25, 0.7, 0.97)

    def before(self, model, opt, lr, strength, g):
        for layer in layers(model)[:-1]:
            u, s, v = torch.linalg.svd(layer.weight, full_matrices=False)
            keep = max(1, round((1 - strength) * len(s)))
            layer.weight.copy_((u[:, :keep] * s[:keep]) @ v[:keep])
        return lr


class RunningTotal(Fault):
    """In a share of the inputs, every example holds the sum of all examples of the batch up to it.

    Imitates meters that deliver their running count where the change since the last reading was expected.
    """

    name, group, strengths, length = "running_total", "data", (0.1, 0.4, 1.0), 40

    def batch(self, x, y, classes, strength, g):
        k = max(1, round(strength * x.shape[1]))
        return torch.cat((x[:, :k].cumsum(0), x[:, k:]), 1), y


class SwappedMoments(Fault):
    """For a share of the numbers, Adam's two averages are exchanged (the second one made positive).

    Imitates an optimizer file whose two lists were read in the wrong order.
    """

    name, group, strengths = "swapped_moments", "optimizer", (0.1, 0.4, 1.0)

    def before(self, model, opt, lr, strength, g):
        for p in model.parameters():
            st = opt.state[p]
            hit = torch.rand(p.shape, generator=g) < strength
            hit.view(-1)[0] = True
            first, second = st["exp_avg"].clone(), st["exp_avg_sq"].clone()
            st["exp_avg"].copy_(torch.where(hit, second, first))
            st["exp_avg_sq"].copy_(torch.where(hit, first.abs(), second))
        return lr


class UnscaledLoss(Fault):
    """The gradients of a few steps are far too large, all by the same factor.

    Imitates training in half precision in which the factor put on the loss is not taken out of the gradients.
    """

    name, group, strengths, length = "unscaled_loss", "step", (8, 64, 1024), 4

    def gradients(self, model, strength, g):
        for p in model.parameters():
            p.grad.mul_(strength)


class SwappedColumns(Fault):
    """A share of the inputs stands in the wrong columns, always the same ones: each holds its neighbour's values.

    Imitates a new data file whose columns are in another order. Average and spread of the inputs stay as they were.
    """

    name, group, strengths, length = "swapped_columns", "data", (0.25, 0.5, 1.0), 50

    def batch(self, x, y, classes, strength, g):
        k = max(2, round(strength * x.shape[1]))
        return torch.cat((x[:, :k].roll(1, 1), x[:, k:]), 1), y


class ResetLayers(Fault):
    """The last one, two or three layers get new random start values; Adam's memory stays.

    Imitates a checkpoint in which some layers were missing under their name, so that they were silently left fresh.
    """

    name, group, strengths = "reset_layers", "weights", (1, 2, 3)

    def before(self, model, opt, lr, strength, g):
        for layer in layers(model)[-strength:]:
            bound = 1 / math.sqrt(layer.in_features)
            for p in (layer.weight, layer.bias):
                p.copy_((2 * torch.rand(p.shape, generator=g) - 1) * bound)
        return lr


class OneBitGradients(Fault):
    """Of every gradient only the sign is left, all with the same size.

    Imitates gradients sent between machines as one bit each, without the size that belongs to them.
    """

    name, group, strengths, length = "one_bit_gradients", "step", (0.001, 0.03, 1.0), 20

    def gradients(self, model, strength, g):
        for p in model.parameters():
            p.grad.copy_(torch.where(p.grad < 0, -strength, strength))


class RestartedCounter(Fault):
    """Adam's step counter falls back to a share of its value; its averages stay.

    Imitates a run continued with a wrong step number: Adam corrects a start that is long over, its steps get small.
    """

    name, group, strengths = "restarted_counter", "optimizer", (0.5, 0.1, 0.01)

    def before(self, model, opt, lr, strength, g):
        for st in opt.state.values():
            st["step"].copy_(torch.floor(st["step"] * strength))
        return lr


class ShrunkWeights(Fault):
    """All weights and biases are multiplied by a factor below one.

    Imitates loading a moving average of the weights that started at zero and was never corrected for it.
    """

    name, group, strengths = "shrunk_weights", "weights", (0.8, 0.5, 0.2)

    def before(self, model, opt, lr, strength, g):
        for p in model.parameters():
            p.mul_(strength)
        return lr


class RowNumbers(Fault):
    """The first input holds the place of the example in its batch, times `strength`, in place of its own value.

    Imitates a saved table whose row numbers were read as the first column. They say nothing about the class.
    """

    name, group, strengths, length = "row_numbers", "data", (0.1, 1.0, 10.0), 30

    def batch(self, x, y, classes, strength, g):
        x = x.clone()
        x[:, 0] = strength * torch.arange(1, len(x) + 1, dtype=x.dtype)
        return x, y


NEW = (
    *(ShuffledUnits(), LabelLeak(), LostFriction(), OffsetGradients(), LowRank()),
    *(RunningTotal(), SwappedMoments(), UnscaledLoss(), SwappedColumns(), ResetLayers()),
    *(OneBitGradients(), RestartedCounter(), ShrunkWeights(), RowNumbers()),
)
