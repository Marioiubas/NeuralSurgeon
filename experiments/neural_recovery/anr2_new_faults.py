"""ANR-2: 14 new kinds of faults in a training run. The interface is in anr2_faults.py."""

from __future__ import annotations

import torch
from anr2_faults import HIDDEN, Fault


def some(n: int, share: float, g: torch.Generator) -> torch.Tensor:
    """The numbers of a random share of n things, at least one."""
    return torch.randperm(n, generator=g)[: max(1, round(share * n))]


class MissingCode(Fault):
    """A share of the input cells holds -999. Imitates a data file that marks missing values with the
    code -999, and a reader that takes the code for a measurement."""

    name, group, strengths, of_the_data, length = "missing_code", "data", (0.002, 0.02, 0.2), True, 30

    def batch(self, x, y, strength, g):
        return torch.where(torch.rand(x.shape, generator=g) < strength, torch.full_like(x, -999.0), x), y


class HugeWeights(Fault):
    """A few weights of the hidden layers become 4096 times as large. Imitates damaged memory cells that hold
    the exponent of a number: a wrong exponent makes the number larger by a power of two."""

    name, group, strengths = "huge_weights", "weights", (1, 4, 16)

    def before(self, model, opt, lr, strength, g):
        for i in HIDDEN:
            w = model[i].weight.view(-1)
            w[torch.randperm(len(w), generator=g)[:strength]] *= 4096.0
        return lr


class ReversedGradients(Fault):
    """The gradients point uphill and are larger by a factor. Imitates a loss with the wrong sign that is also
    summed over the examples instead of averaged."""

    name, group, strengths, length = "reversed_gradients", "step", (1, 8, 64), 15

    def gradients(self, model, strength, g):
        for p in model.parameters():
            p.grad.mul_(-strength)


class ClonedUnits(Fault):
    """A share of the units of each hidden layer gets the incoming weights and the bias of one single unit.
    Imitates a mistake in a copy program that writes the same row again and again."""

    name, group, strengths = "cloned_units", "weights", (0.5, 0.8, 1.0)

    def before(self, model, opt, lr, strength, g):
        for i in HIDDEN:
            rows = some(len(model[i].bias), strength, g)
            for p in (model[i].weight, model[i].bias):
                p[rows] = p[rows[0]].clone()
        return lr


class MissingMean(Fault):
    """The same number is added to all inputs. Imitates a program that forgets to subtract the mean of the raw
    measurements."""

    name, group, strengths, of_the_data, length = "missing_mean", "data", (1, 3, 10), True, 30

    def batch(self, x, y, strength, g):
        return x + strength, y


class BlownMomentum(Fault):
    """Adam's average of the gradients is multiplied by a number, its average of the squares stays right.
    Imitates a state put together from many machines, where the averages were added up and not averaged."""

    name, group, strengths = "blown_momentum", "optimizer", (30, 150, 1000)

    def before(self, model, opt, lr, strength, g):
        for st in opt.state.values():
            st["exp_avg"].mul_(strength)
        return lr


class NoisyGradients(Fault):
    """Random numbers are added to all gradients. Imitates a bad line between two machines that exchange their
    gradients."""

    name, group, strengths, length = "noisy_gradients", "step", (1.0, 10.0, 100.0), 15

    def gradients(self, model, strength, g):
        for p in model.parameters():
            p.grad.add_(torch.randn(p.shape, generator=g), alpha=strength)


class CoarseWeights(Fault):
    """All weights are rounded to multiples of a coarse step; most small ones become zero. Imitates a
    conversion to a number format with far too few digits."""

    name, group, strengths = "coarse_weights", "weights", (0.2, 0.3, 0.4)

    def before(self, model, opt, lr, strength, g):
        for p in model.parameters():
            p.copy_(torch.round(p / strength) * strength)
        return lr


class ShiftedClasses(Fault):
    """A share of the examples carries the number of the next class. Imitates a class file that counts from one,
    read by a program that counts from zero."""

    name, group, strengths, of_the_data, length = "shifted_classes", "data", (0.5, 0.75, 1.0), True, 50

    def batch(self, x, y, strength, g):
        return x, torch.where(torch.rand(y.shape, generator=g) < strength, (y + 1) % 4, y)


class WeightsAsMomentum(Fault):
    """In a share of the places Adam's average of the gradients holds the weight itself. Imitates two buffers
    mixed up while a state is loaded: the next steps pull these weights through zero."""

    name, group, strengths = "weights_as_momentum", "optimizer", (0.01, 0.05, 0.25)

    def before(self, model, opt, lr, strength, g):
        for p in model.parameters():
            hit = torch.rand(p.shape, generator=g) < strength
            opt.state[p]["exp_avg"][hit] = p[hit]
        return lr


class HugeDecay(Fault):
    """The weights, times a number, are added to their own gradients. Imitates a weight decay typed in with a
    wrong exponent for some steps."""

    name, group, strengths, length = "huge_decay", "step", (0.1, 1.0, 10.0), 15

    def gradients(self, model, strength, g):
        for p in model.parameters():
            p.grad.add_(p, alpha=strength)


class LostSigns(Fault):
    """A share of the weights loses its minus sign. Imitates weights stored in a format without signs."""

    name, group, strengths = "lost_signs", "weights", (0.1, 0.3, 1.0)

    def before(self, model, opt, lr, strength, g):
        for i in (*HIDDEN, 6):
            w = model[i].weight
            w.copy_(torch.where(torch.rand(w.shape, generator=g) < strength, w.abs(), w))
        return lr


class MissingLogarithm(Fault):
    """Each input is replaced by exp(strength * input). Imitates measurements that should have been stored as
    logarithms but were stored raw: always positive, most small, a few enormous."""

    name, group, strengths, of_the_data, length = "missing_logarithm", "data", (1.0, 2.0, 4.0), True, 30

    def batch(self, x, y, strength, g):
        return torch.exp(strength * x), y


class GarbageMomentum(Fault):
    """Adam's average of the gradients is replaced by random numbers. Imitates memory that was reserved for the
    state but never filled from the file, so that it holds whatever was there before."""

    name, group, strengths = "garbage_momentum", "optimizer", (0.0001, 0.001, 0.01)

    def before(self, model, opt, lr, strength, g):
        for p in model.parameters():
            opt.state[p]["exp_avg"].copy_(torch.randn(p.shape, generator=g) * strength)
        return lr


NEW = (
    MissingCode(),
    HugeWeights(),
    BlownMomentum(),
    ReversedGradients(),
    ClonedUnits(),
    MissingLogarithm(),
    WeightsAsMomentum(),
    HugeDecay(),
    LostSigns(),
    MissingMean(),
    GarbageMomentum(),
    NoisyGradients(),
    CoarseWeights(),
    ShiftedClasses(),
)
