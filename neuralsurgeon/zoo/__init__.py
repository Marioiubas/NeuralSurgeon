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

# Offset for every seed in the zoo (model init, data, sampling); run_case(seed=)
# sets it, so `neuralsurgeon zoo --seeds 3` runs each case on 3 different draws.
_SEED = 0


@dataclass
class Case:
    name: str
    description: str
    expected: str | None  # detector that must fire; None = healthy, nothing may fire
    fn: Callable[[nn.Module, torch.optim.Optimizer | None, int], None]
    make: Callable[[], tuple[nn.Module, Callable[[nn.Module], torch.optim.Optimizer]]]
    inspect_kw: dict | None = None  # extra inspect() arguments, e.g. expect=
    unsupported: Callable[[], str | None] | None = None  # why it can't run here, if it can't
    # detectors that may also fire because they see real consequences of the bug
    # (an exploding LR also produces NaNs); anything else fails the case
    also: tuple[str, ...] = ()

    def skip_reason(self) -> str | None:
        return self.unsupported() if self.unsupported is not None else None


CASES: dict[str, Case] = {}


def case(name: str, expected: str | None, description: str, unsupported=None, also=(), **inspect_kw):
    def wrap(make):
        def deco(train):
            CASES[name] = Case(name, description, expected, train, make, inspect_kw or None, unsupported, tuple(also))
            return train

        return deco

    return wrap


def _data(n=512, d=20, classes=4, seed=0):
    g = torch.Generator().manual_seed(seed + _SEED)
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


def _standard_loop(model, opt, steps, *, zero_grad=True, loss_fn=None, x_scale=1.0, before_loop=None, data=None):
    x, y = data if data is not None else _data()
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
    torch.manual_seed(_SEED)
    m = mlp()
    return m, lambda m: torch.optim.Adam(m.parameters(), lr=1e-3)


@case("healthy", None, "A correct MLP classifier with Adam. Nothing should be flagged.")(_healthy_make)
def _healthy(model, opt, steps):
    _standard_loop(model, opt, steps)


@case(
    "lr_schedule_jump",
    "lr_jump",
    "Adam at 1e-3, then a schedule bug multiplies the learning rate by 50 a third of the way in.",
    # the consequences of Adam at 0.05: the blow-up, ReLUs killed by huge steps, growing activations
    also=("loss_dynamics", "update_ratio", "exploding_gradients", "dead_units", "activation_growth"),
)(_healthy_make)
def _lr_jump_case(model, opt, steps):
    x, y = _data()
    for i in range(steps):
        if i == steps // 3:
            for g in opt.param_groups:
                g["lr"] *= 50
        j = (i % 8) * 64
        loss = F.cross_entropy(model(x[j : j + 64]), y[j : j + 64])
        opt.zero_grad()
        loss.backward()
        opt.step()


def _explode_make():
    torch.manual_seed(_SEED)
    m = mlp(depth=4, hidden=128)
    return m, lambda m: torch.optim.SGD(m.parameters(), lr=3.0, momentum=0.9)


@case(
    "exploding_lr",
    "exploding_gradients",
    "SGD with a learning rate of 3.0 and momentum: gradients blow up and the run goes to NaN.",
    also=("nonfinite", "dead_units", "update_ratio"),  # the NaN, ReLUs killed by huge steps, the huge steps
)(_explode_make)
def _explode(model, opt, steps):
    _standard_loop(model, opt, steps, x_scale=3.0)


def _vanish_make():
    torch.manual_seed(_SEED)
    m = mlp(depth=12, hidden=64, act=nn.Sigmoid)
    return m, lambda m: torch.optim.SGD(m.parameters(), lr=0.1)


@case(
    "vanishing_sigmoid",
    "vanishing_gradients",
    "A 12-layer sigmoid MLP: gradients shrink by orders of magnitude toward the input.",
    also=("loss_at_chance",),  # nothing learns, so the loss stays at chance
)(_vanish_make)
def _vanish(model, opt, steps):
    _standard_loop(model, opt, steps)


def _dead_make():
    torch.manual_seed(_SEED)
    m = mlp(depth=3, hidden=64)
    with torch.no_grad():
        m[2].bias.fill_(-4.0)  # second hidden layer starts mostly dead
    return m, lambda m: torch.optim.SGD(m.parameters(), lr=0.05)


@case(
    "dead_relu",
    "dead_units",
    "A ReLU layer initialised with a large negative bias: most units never fire.",
    also=("vanishing_gradients", "loss_at_chance"),  # no gradient flows through the dead layer
)(_dead_make)
def _dead(model, opt, steps):
    _standard_loop(model, opt, steps)


@case(
    "missing_zero_grad",
    "grads_not_cleared",
    "The training loop never calls zero_grad(), so gradients pile up across steps.",
    also=("loss_dynamics", "activation_growth"),  # ever-larger effective steps: unstable loss, growing activations
)(_healthy_make)
def _no_zero(model, opt, steps):
    _standard_loop(model, opt, steps, zero_grad=False)


def _dropout_make():
    torch.manual_seed(_SEED)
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
    torch.manual_seed(_SEED)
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
    g = torch.Generator().manual_seed(seed + _SEED)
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
    also=("exploding_gradients", "activation_growth"),  # the blow-up itself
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
    torch.manual_seed(_SEED)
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
    torch.manual_seed(_SEED)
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
    torch.manual_seed(_SEED)
    m = _GaussianHead()
    return m, lambda m: torch.optim.Adam(m.parameters(), lr=1e-3)


@case(
    "healthy_negative_loss",
    None,
    "Heteroscedastic regression with Gaussian NLL: a correct loss that goes negative as the fit tightens.",
)(_nll_make)
def _nll(model, opt, steps):
    g = torch.Generator().manual_seed(0 + _SEED)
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
    torch.manual_seed(_SEED)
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


def _eval_loop(model, opt, steps, *, n_train, label_noise, eval_every=10):
    """Train on n_train examples (a share of their labels replaced at random) and
    log the loss on 1024 clean held-out examples every eval_every steps."""
    g = torch.Generator().manual_seed(7 + _SEED)
    x = torch.randn(n_train + 1024, 20, generator=g)
    w = torch.randn(20, 4, generator=g)
    y = (x @ w).argmax(1)
    xt, yt, xv, yv = x[:n_train], y[:n_train].clone(), x[n_train:], y[n_train:]
    noisy = torch.rand(n_train, generator=g) < label_noise
    yt[noisy] = torch.randint(0, 4, (int(noisy.sum()),), generator=g)
    bs = 32
    for i in range(steps):
        if i % eval_every == 0:
            model.eval()
            with torch.no_grad():
                ns.log(**{"eval/loss": F.cross_entropy(model(xv), yv)})
            model.train()
        j = (i * bs) % n_train
        loss = F.cross_entropy(model(xt[j : j + bs]), yt[j : j + bs])
        opt.zero_grad()
        loss.backward()
        opt.step()


def _wide_make():
    torch.manual_seed(_SEED)
    m = mlp(hidden=256, depth=2)
    return m, lambda m: torch.optim.Adam(m.parameters(), lr=3e-3)


@case(
    "healthy_with_validation",
    None,
    "A correct MLP trained for one pass over 8,192 examples, with a held-out validation loss logged every "
    "10 steps; validation loss follows training loss down. Nothing should be flagged.",
)(_wide_make)
def _healthy_val(model, opt, steps):
    _eval_loop(model, opt, steps, n_train=8192, label_noise=0.0)


@case(
    "overfitting_small_dataset",
    "overfitting",
    "A wide MLP memorizes 96 examples, a third of them with wrong labels: training loss keeps falling "
    "while the held-out validation loss turns and climbs.",
)(_wide_make)
def _overfitting(model, opt, steps):
    _eval_loop(model, opt, steps, n_train=96, label_noise=0.35)


# ---------------------------------------------------------------- runner


def _images(n=512, classes=4, seed=0):
    """Tiny 3x8x8 images whose class sets which colour channel carries a blob."""
    g = torch.Generator().manual_seed(seed + _SEED)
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
    torch.manual_seed(_SEED)
    return cnn(), lambda m: torch.optim.Adam(m.parameters(), lr=1e-3)


@case("healthy_cnn", None, "A correct small CNN with BatchNorm and Adam. Nothing should be flagged.")(_cnn_make)
def _healthy_cnn(model, opt, steps):
    _image_loop(model, opt, steps)


def _dead_conv_make():
    torch.manual_seed(_SEED)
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


def _regression_make():
    torch.manual_seed(_SEED)
    return mlp(d_out=2), lambda m: torch.optim.Adam(m.parameters(), lr=1e-3)


@case(
    "healthy_regression",
    None,
    "2-output MSE regression whose noise floor is 0.69, the same as ln(2): not a classifier at chance.",
)(_regression_make)
def _regression(model, opt, steps):
    # fresh samples every step, so the loss settles at the noise floor instead of memorizing
    g = torch.Generator().manual_seed(1 + _SEED)
    w = torch.randn(20, 2, generator=g) / math.sqrt(20)
    for _ in range(steps):
        x = torch.randn(64, 20, generator=g)
        y = x @ w + math.sqrt(0.66) * torch.randn(64, 2, generator=g)  # noise MSE 0.66, ~ln 2 with fit error
        opt.zero_grad()
        F.mse_loss(model(x), y).backward()
        opt.step()


class _TinyDecoder(nn.Module):
    mask: torch.Tensor

    def __init__(self, vocab=32, d=32, T=8):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.zeros(T, d))
        self.block = nn.TransformerEncoderLayer(d, 2, 64, dropout=0.0, batch_first=True, norm_first=True)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)
        self.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(T), persistent=False)

    def forward(self, tok):
        h = self.emb(tok) + self.pos[: tok.shape[1]]
        h = self.block(h, src_mask=self.mask[: tok.shape[1], : tok.shape[1]], is_causal=True)
        return self.head(self.norm(h))


def _decoder_make():
    torch.manual_seed(_SEED)
    return _TinyDecoder(), lambda m: torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)


@case(
    "healthy_tiny_decoder",
    None,
    "A one-block causal transformer (embedding, pre-LayerNorm, AdamW, linear warmup) learning next-token prediction.",
)(_decoder_make)
def _decoder(model, opt, steps):
    g = torch.Generator().manual_seed(0 + _SEED)
    start = torch.randint(0, 32, (512, 1), generator=g)
    stride = torch.randint(1, 4, (512, 1), generator=g)
    seq = (start + stride * torch.arange(9)) % 32  # each sequence counts up by its own stride
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20))
    model.train()
    for i in range(steps):
        b = seq[(i % 8) * 64 : (i % 8 + 1) * 64]
        opt.zero_grad()
        logits = model(b[:, :-1])
        F.cross_entropy(logits.reshape(-1, 32), b[:, 1:].reshape(-1)).backward()
        opt.step()
        sched.step()


def _sat_make():
    torch.manual_seed(_SEED)
    m = mlp(act=nn.Tanh)
    with torch.no_grad():
        for layer in m:
            if isinstance(layer, nn.Linear):
                layer.weight.mul_(12)  # e.g. init std 1.0 instead of ~1/sqrt(fan_in)
    return m, lambda m: torch.optim.Adam(m.parameters(), lr=1e-3)


@case(
    "saturated_tanh",
    "saturation",
    "A tanh MLP initialised 12x too large: most tanh outputs sit at +-1, where the derivative is ~0.",
)(_sat_make)
def _sat(model, opt, steps):
    _standard_loop(model, opt, steps)


def _eps_make():
    torch.manual_seed(_SEED)
    m = mlp()
    return m, lambda m: torch.optim.Adam(m.parameters(), lr=1e-3, eps=1e-2)


@case(
    "adam_eps_too_large",
    "adam_eps",
    "Adam with eps=1e-2 (instead of 1e-8): eps swamps sqrt(v), so every step is scaled down and learning crawls.",
)(_eps_make)
def _eps(model, opt, steps):
    _standard_loop(model, opt, steps)


@case(
    "unnormalized_inputs",
    "input_scale",
    "Raw, pixel-like inputs (mean ~128, std ~50) fed without standardization.",
)(_healthy_make)
def _unnormalized(model, opt, steps):
    x, y = _data()
    _standard_loop(model, opt, steps, data=(x * 50 + 128, y))


# -- language-model data bugs (Hugging Face calling convention: forward(input_ids, labels) -> loss)


class _LM(nn.Module):
    """The tiny decoder behind a ``forward(input_ids, labels=None)`` that returns the loss."""

    def __init__(self, T=8, shift=True):
        super().__init__()
        self.lm = _TinyDecoder(T=T)
        self.shift = shift

    def forward(self, input_ids, labels=None):
        logits = self.lm(input_ids)
        if labels is None:
            return logits
        if self.shift:  # position t predicts token t+1
            logits, labels = logits[:, :-1], labels[:, 1:]
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)


def _lm_make(T=8, shift=True):
    def make():
        torch.manual_seed(_SEED)
        return _LM(T=T, shift=shift), lambda m: torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)

    return make


def _counting(n=512, length=8, lo=0):
    """Sequences that count up by their own stride, over tokens lo..31."""
    g = torch.Generator().manual_seed(0 + _SEED)
    start = torch.randint(0, 32 - lo, (n, 1), generator=g)
    stride = torch.randint(1, 4, (n, 1), generator=g)
    return lo + (start + stride * torch.arange(length)) % (32 - lo)


def _lm_loop(model, opt, steps, ids, labels):
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20))
    model.train()
    for i in range(steps):
        b = slice((i % 8) * 64, (i % 8 + 1) * 64)
        opt.zero_grad()
        model(input_ids=ids[b], labels=labels[b]).backward()
        opt.step()
        sched.step()


def _padded(real=8, total=32):
    """Real tokens 1..31 followed by padding (token 0), and a mask of the padding."""
    ids = torch.zeros(512, total, dtype=torch.long)
    ids[:, :real] = _counting(length=real, lo=1)
    return ids, ids == 0


@case(
    "healthy_hf_lm",
    None,
    "A causal LM called Hugging Face style, model(input_ids=x, labels=x), that shifts labels internally.",
)(_lm_make())
def _hf_lm(model, opt, steps):
    ids = _counting()
    _lm_loop(model, opt, steps, ids, ids)


@case(
    "labels_not_shifted",
    "unshifted_labels",
    "A custom LM compares the logits at position t with the token at t (not t+1): it learns to copy its input.",
)(_lm_make(shift=False))
def _not_shifted(model, opt, steps):
    ids = _counting()
    _lm_loop(model, opt, steps, ids, ids)


@case(
    "padding_not_masked",
    "padding_in_loss",
    "Sequences padded from 8 to 32 tokens, with labels = input_ids: the loss trains the model to predict padding.",
)(_lm_make(T=32))
def _pad_unmasked(model, opt, steps):
    ids, _pad = _padded()
    _lm_loop(model, opt, steps, ids, ids)


@case(
    "healthy_padding_masked",
    None,
    "The same padded batches, with labels at padding set to -100.",
)(_lm_make(T=32))
def _pad_masked(model, opt, steps):
    ids, pad = _padded()
    _lm_loop(model, opt, steps, ids, ids.masked_fill(pad, -100))


@case(
    "labels_all_masked",
    "ignored_labels",
    "Prompt masking that also masks the response: only the last of 32 positions has a label.",
)(_lm_make(T=32))
def _all_masked(model, opt, steps):
    ids = _counting(length=32)
    labels = ids.clone()
    labels[:, :-1] = -100
    _lm_loop(model, opt, steps, ids, labels)


# -- mixed precision with a GradScaler (float16 autocast on the CPU)


def _no_cpu_amp() -> str | None:
    try:
        torch.amp.GradScaler("cpu")
        with torch.autocast("cpu", dtype=torch.float16):
            (torch.ones(2, 2) @ torch.ones(2, 2)).sum()
    except Exception as e:  # older torch: no CPU GradScaler or no float16 autocast on the CPU
        return f"float16 autocast with a CPU GradScaler is not available: {type(e).__name__}"
    return None


def _amp_loop(model, opt, steps, *, reduction="mean", weight=1.0):
    scaler = torch.amp.GradScaler("cpu")
    s = ns.current()
    if s is not None:
        s.add_state(scaler=scaler)
    x, y = _data()
    model.train()
    for i in range(steps):
        b = slice((i % 8) * 64, (i % 8 + 1) * 64)
        opt.zero_grad()
        with torch.autocast("cpu", dtype=torch.float16):
            loss = F.cross_entropy(model(x[b]).float(), y[b], reduction=reduction)
        scaler.scale(loss * weight).backward()
        scaler.step(opt)
        scaler.update()


def _amp_make(lr):
    def make():
        torch.manual_seed(_SEED)
        return mlp(), lambda m: torch.optim.SGD(m.parameters(), lr=lr)

    return make


@case(
    "healthy_amp",
    None,
    "float16 autocast with a GradScaler and a summed loss: the scaler skips a few steps while it calibrates.",
    unsupported=_no_cpu_amp,
)(_amp_make(1e-3))
def _amp_ok(model, opt, steps):
    _amp_loop(model, opt, steps, reduction="sum")


@case(
    "amp_huge_loss_weight",
    "amp_scale",
    "A loss weighted by 1e6 (learning rate scaled down to match) under float16 autocast: gradients exceed the "
    "float16 range unscaled, so the GradScaler keeps the scale below 1.",
    unsupported=_no_cpu_amp,
)(_amp_make(1e-7))
def _amp_bad(model, opt, steps):
    _amp_loop(model, opt, steps, weight=1e6)


@case(
    "disk_full",
    "lost_records",
    "A correct run whose disk is full for a third of the training: that part of the record is missing.",
)(_healthy_make)
def _disk_full(model, opt, steps):
    session = ns.current()
    assert session is not None and session._writer is not None
    write = session._writer._write_batch

    def full_disk(st, tensors, values, hist, scalars, part):
        if any(steps // 3 <= s < 2 * steps // 3 for s, _, _ in scalars):
            raise OSError(28, "No space left on device")
        write(st, tensors, values, hist, scalars, part)

    session._writer._write_batch = full_disk  # type: ignore[method-assign]
    _standard_loop(model, opt, steps)


def run_case(
    name: str,
    runs_dir: str | Path = "runs/zoo",
    steps: int = 200,
    verbose: bool = False,
    seed: int = 0,
    profile: str | None = None,
):
    """Run one case and analyze it. ``seed`` offsets every random draw in the
    case; ``profile`` records with that capture profile instead of the zoo's
    default cadence."""
    global _SEED
    c = CASES[name]
    cadence = {"profile": profile} if profile else {"hist_every": 20, "weight_every": 5, "update_every": 5}
    _SEED, prev = seed, _SEED
    try:
        model, make_opt = c.make()
        opt = make_opt(model)
        suffix = (f"-s{seed}" if seed else "") + (f"-{profile}" if profile else "")
        with ns.inspect(
            model,
            opt,
            run=f"zoo-{name}{suffix}",
            runs_dir=runs_dir,
            verbose=verbose,
            analyze=False,
            **cadence,
            **(c.inspect_kw or {}),
        ) as s:
            c.fn(model, opt, steps)
    finally:
        _SEED = prev
    findings = ns.analysis.analyze(s.path)
    return s.path, findings


def diagnose(findings: list[dict], expected: str | None, also: tuple[str, ...] = ()) -> tuple[bool, str]:
    """Strict verdict on one case's findings: (passed, reason).

    - a detector that crashed fails the case;
    - healthy (``expected`` None): no warning or error at all;
    - bug: ``expected`` must be the top-ranked warning/error, and every other
      warning/error must come from ``also``, the case's declared side effects;
      an info-level ``expected`` passes only when nothing is a warning/error.
    """
    crashed = sorted({f["detector"] for f in findings if (f.get("evidence") or {}).get("detector_error")})
    if crashed:
        return False, f"detector crashed: {', '.join(crashed)}"
    serious = [f for f in findings if f["severity"] in ("warning", "error")]
    if expected is None:
        return (True, "clean") if not serious else (False, f"false alarm: {serious[0]['detector']}")
    if not any(f["detector"] == expected for f in serious):
        # A detector that only ever reports at info level (input_scale) is caught
        # when it is present and nothing else is serious.
        if any(f["detector"] == expected for f in findings) and not serious:
            return True, "caught (info)"
        return False, "missed"
    if serious[0]["detector"] != expected:
        return False, f"ranked below {serious[0]['detector']}"
    stray = sorted({f["detector"] for f in serious} - {expected} - set(also))
    if stray:
        return False, f"unexpected: {', '.join(stray)}"
    return True, "caught"


def score(findings: list[dict], expected: str | None, also: tuple[str, ...] = ()) -> bool:
    return diagnose(findings, expected, also)[0]
