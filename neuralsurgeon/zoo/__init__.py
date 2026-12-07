"""The bug zoo: small training scripts with known, deliberately planted bugs.

Each case states which detector should catch its bug. ``neuralsurgeon zoo``
runs all of them and scores the diagnosis engine; the test suite does the
same. The healthy case must produce no warnings or errors.

All cases run on CPU in a few seconds with synthetic data.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import neuralsurgeon as ns


@dataclass
class Case:
    name: str
    description: str
    expected: str | None  # detector that must fire; None = healthy, nothing may fire
    fn: Callable[[nn.Module, torch.optim.Optimizer | None, int], None]
    make: Callable[[], tuple[nn.Module, Callable[[nn.Module], torch.optim.Optimizer]]]
    inspect_kw: dict | None = None  # extra inspect() arguments, e.g. expect=
    unsupported: Callable[[], str | None] | None = None  # why it can't run here, if it can't

    def skip_reason(self) -> str | None:
        return self.unsupported() if self.unsupported is not None else None


CASES: dict[str, Case] = {}


def case(name: str, expected: str | None, description: str, unsupported=None, **inspect_kw):
    def wrap(make):
        def deco(train):
            CASES[name] = Case(name, description, expected, train, make, inspect_kw or None, unsupported)
            return train

        return deco

    return wrap


def _data(n=512, d=20, classes=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    w = torch.randn(d, classes, generator=g)
    y = (x @ w).argmax(1)
    return x, y


def _batches(x, y, bs=64):
    i = 0
    while True:
        j = (i % (len(x) // bs)) * bs
        yield x[j : j + bs], y[j : j + bs]
        i += 1


def mlp(d_in=20, hidden=64, depth=3, d_out=4, act=nn.ReLU, dropout=0.0):
    layers: list[nn.Module] = []
    d = d_in
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), act()]
        if dropout:
            layers.append(nn.Dropout(dropout))
        d = hidden
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


def _standard_loop(model, opt, steps, *, zero_grad=True, loss_fn=None, x_scale=1.0, before_loop=None):
    x, y = _data()
    if before_loop:
        before_loop(model)
    it = _batches(x * x_scale, y)
    for _ in range(steps):
        xb, yb = next(it)
        out = model(xb)
        loss = loss_fn(out, yb) if loss_fn else F.cross_entropy(out, yb)
        ns.log(loss=loss)
        if zero_grad:
            opt.zero_grad()
        loss.backward()
        opt.step()


# ---------------------------------------------------------------- cases


def _healthy_make():
    torch.manual_seed(0)
    m = mlp()
    return m, lambda m: torch.optim.Adam(m.parameters(), lr=1e-3)


@case("healthy", None, "A correct MLP classifier with Adam. Nothing should be flagged.")(_healthy_make)
def _healthy(model, opt, steps):
    _standard_loop(model, opt, steps)


def _explode_make():
    torch.manual_seed(0)
    m = mlp(depth=4, hidden=128)
    return m, lambda m: torch.optim.SGD(m.parameters(), lr=3.0, momentum=0.9)


@case(
    "exploding_lr",
    "exploding_gradients",
    "SGD with a learning rate of 3.0 and momentum: gradients blow up and the run goes to NaN.",
)(_explode_make)
def _explode(model, opt, steps):
    _standard_loop(model, opt, steps, x_scale=3.0)


def _vanish_make():
    torch.manual_seed(0)
    m = mlp(depth=12, hidden=64, act=nn.Sigmoid)
    return m, lambda m: torch.optim.SGD(m.parameters(), lr=0.1)


@case(
    "vanishing_sigmoid",
    "vanishing_gradients",
    "A 12-layer sigmoid MLP: gradients shrink by orders of magnitude toward the input.",
)(_vanish_make)
def _vanish(model, opt, steps):
    _standard_loop(model, opt, steps)


def _dead_make():
    torch.manual_seed(0)
    m = mlp(depth=3, hidden=64)
    with torch.no_grad():
        m[2].bias.fill_(-4.0)  # second hidden layer starts mostly dead
    return m, lambda m: torch.optim.SGD(m.parameters(), lr=0.05)


@case("dead_relu", "dead_units", "A ReLU layer initialised with a large negative bias: most units never fire.")(
    _dead_make
)
def _dead(model, opt, steps):
    _standard_loop(model, opt, steps)


@case(
    "missing_zero_grad",
    "grads_not_cleared",
    "The training loop never calls zero_grad(), so gradients pile up across steps.",
)(_healthy_make)
def _no_zero(model, opt, steps):
    _standard_loop(model, opt, steps, zero_grad=False)


def _dropout_make():
    torch.manual_seed(0)
    m = mlp(dropout=0.3)
    return m, lambda m: torch.optim.Adam(m.parameters(), lr=1e-3)


@case(
    "eval_mode",
    "eval_mode_during_training",
    "model.eval() is called before the loop (e.g. after validation) and never undone.",
)(_dropout_make)
def _eval(model, opt, steps):
    _standard_loop(model, opt, steps, before_loop=lambda m: m.eval())


def _naive_bce(out, y):
    p = torch.sigmoid(out[:, 0])
    t = (y % 2).float()
    return -(t * torch.log(p) + (1 - t) * torch.log(1 - p)).mean()


@case(
    "nan_loss",
    "nonfinite",
    "A hand-written binary cross-entropy with log(sigmoid(x)): large logits make log(0) = -inf.",
)(_healthy_make)
def _nan_loss(model, opt, steps):
    _standard_loop(model, opt, steps, loss_fn=_naive_bce, x_scale=50.0)


class _Detached(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = mlp()
        self.aux = nn.Linear(20, 4)

    def forward(self, x):
        return self.body(x) + self.aux(x).detach()  # bug: aux is cut out of the graph


def _detached_make():
    torch.manual_seed(0)
    m = _Detached()
    return m, lambda m: torch.optim.Adam(m.parameters(), lr=1e-3)


@case(
    "detached_branch",
    "params_without_grad",
    "A branch's output is .detach()ed by mistake, so its parameters never train.",
)(_detached_make)
def _detached(model, opt, steps):
    _standard_loop(model, opt, steps)


def _big_data(seed=0, shuffled=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(4096, 20, generator=g)
    w = torch.randn(20, 4, generator=g)
    y = torch.randint(0, 4, (4096,), generator=g) if shuffled else (x @ w).argmax(1)
    return x, y


def _cycle_loop(model, opt, steps, *, x, y, loss_sign=1.0, x_fn=lambda b: b, same_batch=False):
    for i in range(steps):
        j = 0 if same_batch else (i * 64) % len(x)
        xb, yb = x_fn(x[j : j + 64]), y[j : j + 64]
        loss = loss_sign * F.cross_entropy(model(xb).float(), yb)  # loss captured from backward()
        opt.zero_grad()
        loss.backward()
        opt.step()


@case(
    "shuffled_labels",
    "loss_at_chance",
    "Labels are shuffled independently of the inputs, so there is nothing to learn.",
)(_healthy_make)
def _shuffled(model, opt, steps):
    x, y = _big_data(shuffled=True)
    _cycle_loop(model, opt, steps, x=x, y=y)


@case(
    "repeated_batch",
    "repeated_batch",
    "The batch is taken from a fresh iterator every step, so the model sees the same batch forever.",
)(_healthy_make)
def _repeat(model, opt, steps):
    x, y = _big_data()
    _cycle_loop(model, opt, steps, x=x, y=y, same_batch=True)


@case(
    "flipped_loss_sign",
    "loss_sign",
    "The loss is negated, so the optimizer maximizes cross-entropy and activations blow up.",
)(_healthy_make)
def _flipped(model, opt, steps):
    x, y = _big_data()
    _cycle_loop(model, opt, steps, x=x, y=y, loss_sign=-1.0)


def _no_cpu_half_matmul() -> str | None:
    try:
        torch.ones(2, 2, dtype=torch.half) @ torch.ones(2, 2, dtype=torch.half)
    except RuntimeError:
        return f"torch {torch.__version__} has no float16 matmul on CPU"
    return None


def _fp16_make():
    torch.manual_seed(0)
    m = mlp().half()
    return m, lambda m: torch.optim.SGD(m.parameters(), lr=1e-4)


@case(
    "fp16_unscaled_inputs",
    "precision_headroom",
    "A float16 model fed unscaled inputs: activations run into the float16 limit of 65504.",
    unsupported=_no_cpu_half_matmul,
)(_fp16_make)
def _fp16(model, opt, steps):
    x, y = _big_data()
    _cycle_loop(model, opt, steps, x=x, y=y, x_fn=lambda b: (b * 2000).half())


# ------------------------------------------------- healthy controls
# Correct training loops that use patterns a careless detector would flag.
# None of them may produce a warning or an error.


@case(
    "healthy_grad_accum",
    None,
    "Correct gradient accumulation: 4 micro-batches per optimizer step, zero_grad once per step.",
)(_healthy_make)
def _accum(model, opt, steps):
    x, y = _data()
    it = _batches(x, y, bs=16)
    for _ in range(steps):
        opt.zero_grad()
        for _ in range(4):
            xb, yb = next(it)
            (F.cross_entropy(model(xb), yb) / 4).backward()
        opt.step()


def _frozen_make():
    torch.manual_seed(0)
    m = mlp()
    for p in m[0].parameters():  # a frozen "pretrained" first layer
        p.requires_grad_(False)
    return m, lambda m: torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01)


@case(
    "healthy_frozen_backbone",
    None,
    "Fine-tuning with a frozen first layer; the optimizer still holds the frozen parameters.",
)(_frozen_make)
def _frozen(model, opt, steps):
    _standard_loop(model, opt, steps)


class _GaussianHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = mlp(d_out=2)

    def forward(self, x):
        out = self.body(x)
        return out[:, 0], out[:, 1]  # mean, log-variance


def _nll_make():
    torch.manual_seed(0)
    m = _GaussianHead()
    return m, lambda m: torch.optim.Adam(m.parameters(), lr=1e-3)


@case(
    "healthy_negative_loss",
    None,
    "Heteroscedastic regression with Gaussian NLL: a correct loss that goes negative as the fit tightens.",
)(_nll_make)
def _nll(model, opt, steps):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(512, 20, generator=g)
    y = x @ torch.randn(20, generator=g) * 0.3 + 0.01 * torch.randn(512, generator=g)
    for i in range(steps):
        j = (i * 64) % 512
        mu, logv = model(x[j : j + 64])
        loss = F.gaussian_nll_loss(mu, y[j : j + 64], logv.exp())
        opt.zero_grad()
        loss.backward()
        opt.step()


def _sched_make():
    torch.manual_seed(0)
    m = mlp(dropout=0.1)
    return m, lambda m: torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9, nesterov=True)


@case("healthy_warmup_cosine", None, "SGD with dropout, linear warmup then cosine decay to zero.")(_sched_make)
def _sched(model, opt, steps):
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    )
    x, y = _big_data()
    for i in range(steps):
        j = (i * 64) % len(x)
        loss = F.cross_entropy(model(x[j : j + 64]), y[j : j + 64])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()


@case(
    "intended_overfit_one_batch",
    None,
    "Overfitting a single batch on purpose (a standard sanity check), declared with "
    "inspect(expect=['repeated_batch']): the repeated batch is reported as info, not a warning.",
    expect=("repeated_batch",),
)(_healthy_make)
def _overfit(model, opt, steps):
    x, y = _big_data()
    _cycle_loop(model, opt, steps, x=x, y=y, same_batch=True)


# ---------------------------------------------------------------- runner


def _images(n=512, classes=4, seed=0):
    """Tiny 3x8x8 images whose class sets which colour channel carries a blob."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, classes, (n,), generator=g)
    x = 0.5 * torch.randn(n, 3, 8, 8, generator=g)
    for c in range(classes):
        x[y == c, c % 3, 2 + c : 5 + c, 2:6] += 2.0
    return x, y


def cnn(channels=16, bn=True):
    layers: list[nn.Module] = [nn.Conv2d(3, channels, 3, padding=1)]
    if bn:
        layers.append(nn.BatchNorm2d(channels))
    layers += [
        nn.ReLU(),
        nn.Conv2d(channels, channels, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(channels, 4),
    ]
    return nn.Sequential(*layers)


def _image_loop(model, opt, steps):
    x, y = _images()
    it = _batches(x, y)
    model.train()
    for _ in range(steps):
        xb, yb = next(it)
        opt.zero_grad()
        F.cross_entropy(model(xb), yb).backward()
        opt.step()


def _cnn_make():
    torch.manual_seed(0)
    return cnn(), lambda m: torch.optim.Adam(m.parameters(), lr=1e-3)


@case("healthy_cnn", None, "A correct small CNN with BatchNorm and Adam. Nothing should be flagged.")(_cnn_make)
def _healthy_cnn(model, opt, steps):
    _image_loop(model, opt, steps)


def _dead_conv_make():
    torch.manual_seed(0)
    m = cnn()
    with torch.no_grad():
        m[3].bias[:12].fill_(-20.0)  # 12 of the 16 channels of the second conv never fire
    return m, lambda m: torch.optim.SGD(m.parameters(), lr=0.05)


@case(
    "dead_conv_channels",
    "dead_units",
    "Most channels of a conv layer start with a large negative bias and never fire.",
)(_dead_conv_make)
def _dead_conv(model, opt, steps):
    _image_loop(model, opt, steps)


def run_case(name: str, runs_dir: str | Path = "runs/zoo", steps: int = 200, verbose: bool = False):
    c = CASES[name]
    model, make_opt = c.make()
    opt = make_opt(model)
    with ns.inspect(
        model,
        opt,
        run=f"zoo-{name}",
        runs_dir=runs_dir,
        verbose=verbose,
        hist_every=20,
        weight_every=5,
        update_every=5,
        analyze=False,
        **(c.inspect_kw or {}),
    ) as s:
        c.fn(model, opt, steps)
    findings = ns.analysis.analyze(s.path)
    return s.path, findings


def score(findings: list[dict], expected: str | None) -> bool:
    serious = [f for f in findings if f["severity"] in ("warning", "error")]
    if expected is None:
        return not serious
    return any(f["detector"] == expected for f in serious)
