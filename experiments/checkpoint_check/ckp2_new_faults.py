"""CKP-2: 14 new kinds of faults in a training run."""

from __future__ import annotations

import torch
from ckp2_faults import Fault, hit, layers, some, symbols


class LabelsFilledWithZero(Fault):
    """A share of the labels becomes class 0.

    Imitates: labels that are missing in the table are read as 0, a class that exists.
    """

    name, group, strengths, length = "labels_filled_with_zero", "data", (0.2, 0.6, 1.0), 50

    def batch(self, x, y, classes, strength, g):
        return x, torch.where(hit(y, strength, g), 0, y)


class WrongMemoryOrder(Fault):
    """In every layer but the last, a share of the rows keeps its numbers, but in the order of columns, not of rows.

    Imitates: a checkpoint written row by row and read column by column.
    """

    name, group, strengths = "wrong_memory_order", "weights", (0.03, 0.2, 1.0)

    def before(self, model, opt, lr, strength, g):
        for layer in layers(model)[:-1]:
            k = max(2, round(strength * len(layer.weight)))
            block = layer.weight[:k].flatten(1).clone()
            layer.weight[:k] = block.reshape(-1, k).t().reshape(layer.weight[:k].shape)
        return lr


class SuperposedExamples(Fault):
    """A share of the examples is the sum of itself and three others, with its own class; symbols are added in a circle.

    Imitates: a buffer that is not cleared between recordings, or a picture exposed several times.
    """

    name, group, strengths, length = "superposed_examples", "data", (0.1, 0.4, 1.0), 50

    def batch(self, x, y, classes, strength, g):
        rows = some(len(x), strength, g)
        total = x[rows] + sum(x[torch.randint(0, len(x), (len(rows),), generator=g)] for _ in range(3))
        x = x.clone()
        x[rows] = total % classes if symbols(x) else total
        return x, y


class LostPage(Fault):
    """One run of neighbouring numbers in the weights of every layer is zero.

    Imitates: a part of a weight file that never arrived and reads as zeros.
    """

    name, group, strengths = "lost_page", "weights", (0.03, 0.2, 0.8)

    def before(self, model, opt, lr, strength, g):
        for layer in layers(model):
            w = layer.weight.view(-1)
            start = int(torch.randint(0, len(w), (1,), generator=g))
            w[(start + torch.arange(max(1, round(strength * len(w))))) % len(w)] = 0.0
        return lr


class HeldInputs(Fault):
    """In a share of the examples, every group of four neighbouring inputs has the value of its first one.

    Imitates: a sensor that is read too seldom, so that its last value is written again and again. Symbols alike.
    """

    name, group, strengths, length = "held_inputs", "data", (0.1, 0.4, 1.0), 50

    def batch(self, x, y, classes, strength, g):
        flat = x.flatten(1).clone()
        at = torch.arange(flat.shape[1])
        rows = some(len(x), strength, g)
        flat[rows] = flat[rows][:, at - at % 4]
        return flat.view_as(x), y


class WrongZeroPoint(Fault):
    """In every layer the weights of the first half of the inputs move up, those of the other half down, all by the
    same amount: `strength` times their spread.

    Imitates: weights stored as small integers in two blocks, turned back with each other's zero point.
    """

    name, group, strengths = "wrong_zero_point", "weights", (0.2, 0.7, 2.5)

    def before(self, model, opt, lr, strength, g):
        for layer in layers(model):
            w = layer.weight.view(len(layer.weight), -1)
            move = strength * float(w.std())
            half = w.shape[1] // 2
            w[:, :half] += move
            w[:, half:] -= move
        return lr


class MisalignedLabels(Fault):
    """A share of the examples get the classes of the example before them.

    Imitates: a file of examples and a file of labels that have slipped by one line.
    """

    name, group, strengths, length = "misaligned_labels", "data", (0.2, 0.6, 1.0), 50

    def batch(self, x, y, classes, strength, g):
        rows = some(len(x), max(strength, 2 / len(x)), g)
        y = y.clone()
        y[rows] = y[rows.roll(1)]
        return x, y


class NoisyWeights(Fault):
    """Random numbers are added to the weights of all layers, `strength` times their spread.

    Imitates: noise meant for privacy or exploration that is added once to the weights and never taken off.
    """

    name, group, strengths = "noisy_weights", "weights", (0.15, 0.5, 2.0)

    def before(self, model, opt, lr, strength, g):
        for layer in layers(model):
            w = layer.weight
            w.add_(torch.randn(w.shape, generator=g) * w.std(), alpha=strength)
        return lr


class SummedMomentum(Fault):
    """exp_avg of every unit gets `strength` times the sum of exp_avg over all units of its layer on top.

    Imitates: optimizer states of several machines added up over the wrong axis, so that all units run the same way.
    """

    name, group, strengths = "summed_momentum", "optimizer", (0.3, 3.0, 30.0)

    def before(self, model, opt, lr, strength, g):
        for st in opt.state.values():
            m = st["exp_avg"]
            m.add_(m.sum(0, keepdim=True).expand_as(m).clone(), alpha=strength)
        return lr


class ForgottenAscent(Fault):
    """Before every step the weights move a fixed distance uphill, against exp_avg's way down, and stay there.

    Imitates: sharpness-aware training whose trial step uphill is never taken back.
    """

    name, group, strengths, length = "forgotten_ascent", "step", (0.02, 0.06, 0.18), 40

    def before(self, model, opt, lr, strength, g):
        size = sum(float(st["exp_avg"].square().sum()) for st in opt.state.values()) ** 0.5
        for p in model.parameters():
            p.add_(opt.state[p]["exp_avg"], alpha=strength / (size + 1e-12))
        return lr


class LeakingMemory(Fault):
    """In every step exp_avg_sq keeps only the share `strength` of itself: soon it knows only the last few steps.

    Imitates: a wrong second beta after a change of settings; the steps of all weights grow, bit by bit.
    """

    name, group, strengths, length = "leaking_memory", "optimizer", (0.8, 0.2, 0.0), 40

    def before(self, model, opt, lr, strength, g):
        for st in opt.state.values():
            v = st["exp_avg_sq"]
            v.copy_(torch.maximum(v * strength, 1e-6 * v.mean()))
        return lr


class SecondOptimizer(Fault):
    """Before every step of Adam the weights also take a plain step along exp_avg, not measured by exp_avg_sq.

    Imitates: a second optimizer, plain descent with momentum, still registered for the same weights. A tensor moves
    at most a fifth of its own size in one step.
    """

    name, group, strengths, length = "second_optimizer", "step", (0.2, 1.5, 5.0), 20

    def before(self, model, opt, lr, strength, g):
        for p in model.parameters():
            m = opt.state[p]["exp_avg"]
            most = 0.2 * float(p.norm()) / (float(m.norm()) + 1e-12)
            p.sub_(m, alpha=min(strength, most))
        return lr


class UnderflowedMemory(Fault):
    """The smallest numbers of exp_avg_sq, a share of every tensor, fall to almost nothing; the others stay.

    Imitates: a state saved in half precision, where small squares vanish: the quietest weights take the largest steps.
    """

    name, group, strengths = "underflowed_memory", "optimizer", (0.2, 0.7, 0.99)

    def before(self, model, opt, lr, strength, g):
        for st in opt.state.values():
            v = st["exp_avg_sq"]
            limit = v.reshape(-1).sort().values[int(strength * (v.numel() - 1))]
            v.copy_(torch.where(v <= limit, 1e-10 * v.mean(), v))
        return lr


class GradientsOfTheNeighbour(Fault):
    """In a share of every layer each unit gets the gradient of the unit before it, the same way in every step.

    Imitates: gradient pieces gathered from several machines and put back one place too far.
    """

    name, group, strengths, length = "gradients_of_the_neighbour", "step", (0.1, 0.4, 1.0), 50

    def gradients(self, model, strength, g):
        for p in model.parameters():
            k = max(2, round(strength * len(p)))
            p.grad[:k] = p.grad[:k].roll(1, 0)


NEW = (
    *(LabelsFilledWithZero(), WrongMemoryOrder(), SummedMomentum(), ForgottenAscent()),
    *(HeldInputs(), LostPage(), LeakingMemory(), SecondOptimizer()),
    *(MisalignedLabels(), WrongZeroPoint(), UnderflowedMemory(), GradientsOfTheNeighbour()),
    *(NoisyWeights(), SuperposedExamples()),
)
