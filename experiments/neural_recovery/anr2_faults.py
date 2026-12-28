"""ANR-2: what a fault is, and the four known kinds (ANR2_REGISTRATION.md).

A kind of fault is a subclass of Fault. It acts on `length` training steps in a row. In each
of them, in this order: `batch` may change the examples, `before` may change the network, the
optimizer or the learning rate of the step, then the loss and the gradients are computed,
`gradients` may change them, then Adam does its step.
"""

from __future__ import annotations

import torch
from torch import nn

HIDDEN = (0, 2, 4)  # the layers whose outputs go through a ReLU


class Fault:
    name = ""
    group = ""  # "data", "weights", "optimizer" or "step"
    strengths: tuple = ()  # three, from weak to strong
    of_the_data = False  # True: whoever reads the same data again meets it again. Then only `batch` may act
    length = 1  # steps; at most 15, or 50 if of_the_data

    def batch(self, x: torch.Tensor, y: torch.Tensor, strength, g: torch.Generator):
        """64 examples with 8 inputs, and their classes 0 to 3. Return both, new or unchanged."""
        return x, y

    def before(self, model: nn.Sequential, opt: torch.optim.Adam, lr: float, strength, g: torch.Generator) -> float:
        """May change `model` and `opt` in place. Returns the learning rate for this step only."""
        return lr

    def gradients(self, model: nn.Sequential, strength, g: torch.Generator) -> None:
        """May change the p.grad of the parameters in place."""


class Spike(Fault):
    name, group, strengths, length = "spike", "step", (100,), 5

    def before(self, model, opt, lr, strength, g):
        return lr * strength


class ScaledInputs(Fault):
    name, group, strengths, of_the_data, length = "data", "data", (50,), True, 20

    def batch(self, x, y, strength, g):
        return x * strength, y


class DeadUnits(Fault):
    name, group, strengths = "units", "weights", (0.5,)

    def before(self, model, opt, lr, strength, g):
        for i in HIDDEN:
            bias = model[i].bias
            bias[torch.randperm(len(bias), generator=g)[: round(strength * len(bias))]] = -1000.0
        return lr


class BlownMemory(Fault):
    name, group, strengths = "memory", "optimizer", (100,)

    def before(self, model, opt, lr, strength, g):
        for st in opt.state.values():
            st["exp_avg_sq"].mul_(strength)
        return lr


KNOWN = (Spike(), ScaledInputs(), DeadUnits(), BlownMemory())
