"""CKP-2: worlds of three families. Every case has its own network, task and settings, drawn from its seed.

Step s is the step with index s. "After step c" = c + 1 steps done; that is what the recorder's
snapshot c holds. The decision is made after step 1,500.
"""

from __future__ import annotations

import copy
import hashlib
import math
import random

import torch
import torch.nn.functional as F
from torch import nn

R, T, END, EVERY = 1500, 2500, 5000, 20  # decision, end of the undisturbed run, most executed steps, validation
HELD = tuple(range(600, R + 1, 100))
FAMILIES = ("connected", "convolution", "transformer")
ACT = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}
OPT = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
LENGTH = 16  # symbols in a sequence


def number(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:15], 16)


def draw(family: str, seed: int, attempt: int) -> dict:
    r = random.Random(f"ckp2|{family}|{seed}|{attempt}")
    cfg = {
        "family": family,
        "act": r.choice(tuple(ACT)),
        "opt": r.choice(tuple(OPT)),
        "clip": r.choice((None, 1.0)),
        "plan": r.choice(("constant", "warm-up", "drop")),
        "drop_at": r.randrange(700, 1401),
    }
    if family == "connected":
        return cfg | {
            "inputs": r.choice((8, 16, 32)),
            "classes": r.choice((2, 4, 10)),
            "layers": r.choice((2, 3, 4)),
            "units": r.choice((64, 128, 256)),
            "batch": r.choice((32, 64, 128)),
            "lr": r.choice((1e-4, 3e-4, 1e-3)),
        }
    if family == "convolution":
        return cfg | {
            "classes": r.choice((2, 4, 10)),
            "layers": r.choice((2, 3)),
            "units": r.choice((8, 16, 32)),
            "norm": r.choice((False, True)),
            "batch": r.choice((16, 32, 64)),
            "lr": r.choice((1e-4, 3e-4, 1e-3)),
        }
    return cfg | {
        "classes": r.choice((8, 12, 16)),
        "layers": r.choice((1, 2, 3)),
        "units": r.choice((16, 24, 32)),
        "batch": r.choice((16, 32)),
        "lr": r.choice((3e-4, 1e-3, 2e-3)),
    }


def planned_lr(cfg: dict, step: int) -> float:
    """constant; or 100 steps of warm-up, then falling to a tenth at step 2,500; or a drop to a third at one step."""
    if cfg["plan"] == "drop":
        return cfg["lr"] * (1 / 3 if step >= cfg["drop_at"] else 1)
    if cfg["plan"] == "warm-up":
        if step < 100:
            return cfg["lr"] * (step + 1) / 100
        return cfg["lr"] * (0.55 + 0.45 * math.cos(math.pi * min(1, (step - 100) / (T - 100))))
    return cfg["lr"]


class Block(nn.Module):
    def __init__(self, d: int, act):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.act, self.down = nn.Linear(d, 4 * d), act(), nn.Linear(4 * d, d)

    def forward(self, h):
        n, t, d = h.shape
        q, k, v = self.qkv(self.norm1(h)).view(n, t, 3, 2, d // 2).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + self.out(a.transpose(1, 2).reshape(n, t, d))
        return h + self.down(self.act(self.up(self.norm2(h))))


class Transformer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        d, act = cfg["units"], ACT[cfg["act"]]
        self.symbols, self.places = nn.Embedding(cfg["classes"], d), nn.Embedding(LENGTH, d)
        self.blocks = nn.ModuleList(Block(d, act) for _ in range(cfg["layers"]))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, cfg["classes"])

    def forward(self, x):
        h = self.symbols(x) + self.places.weight
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm(h))


def network(cfg: dict) -> nn.Module:
    act, c = ACT[cfg["act"]], cfg["units"]
    if cfg["family"] == "transformer":
        return Transformer(cfg)
    parts: list = []
    if cfg["family"] == "connected":
        size = cfg["inputs"]
        for _ in range(cfg["layers"]):
            parts += [nn.Linear(size, c), act()]
            size = c
        return nn.Sequential(*parts, nn.Linear(size, cfg["classes"]))
    size = 1
    for i in range(cfg["layers"]):
        parts += [nn.Conv2d(size, c, 3, padding=1), act()]
        parts += [nn.BatchNorm2d(c)] if cfg["norm"] else []
        parts += [nn.MaxPool2d(2)] if i == 0 else []
        size = c
    return nn.Sequential(*parts, nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(4 * c, cfg["classes"]))


def new_run(cfg: dict, seed: int):
    torch.manual_seed(seed)
    model = network(cfg)
    return model, OPT[cfg["opt"]](model.parameters(), lr=cfg["lr"])


def state(model, opt) -> tuple:
    return copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())


def digest(weights: dict, optimizer: dict) -> str:
    """Of one checkpoint: weights, buffers and Adam's memory."""
    h = hashlib.sha256()
    for name in sorted(weights):
        h.update(name.encode() + weights[name].contiguous().numpy().tobytes())
    for i in sorted(optimizer["state"]):
        for k in ("exp_avg", "exp_avg_sq", "step"):
            h.update(optimizer["state"][i][k].contiguous().numpy().tobytes())
    return h.hexdigest()


def loss_of(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(out.reshape(-1, out.shape[-1]), y.reshape(-1))


def loss_on(model, xy) -> float | None:
    training = model.training
    model.eval()
    with torch.no_grad():
        v = loss_of(model(xy[0]), xy[1]).item()
    model.train(training)
    return v if math.isfinite(v) else None


def average(five: list) -> float:
    a, b, c, d, e = (x[2] for x in five)
    return (a + b + c + d + e) / 5


class World:
    """A drawn world and its undisturbed run. `fit` says whether it can be used to measure."""

    def __init__(self, family: str, seed: int, attempt: int):
        torch.set_num_threads(1)
        self.seed, self.attempt, self.cfg = seed, attempt, draw(family, seed, attempt)
        self.name = f"ckp2|{family}|{seed}|{attempt}"
        cfg, g = self.cfg, torch.Generator().manual_seed(number(f"{self.name}|teacher"))
        if family == "transformer":  # the next symbol hangs on the last two
            table = torch.softmax(5 * torch.randn(cfg["classes"], cfg["classes"], cfg["classes"], generator=g), -1)
            self.table = table.cumsum(-1)
        else:
            inputs = cfg.get("inputs", 1)
            first = nn.Linear(inputs, 64) if family == "connected" else nn.Conv2d(1, 8, 3)
            size = 64 if family == "connected" else 288
            self.teach = nn.Sequential(first, nn.Tanh(), nn.Flatten(), nn.Linear(size, cfg["classes"]))
            with torch.no_grad():
                for p in self.teach.parameters():
                    p.copy_(torch.randn(p.shape, generator=g) * (1.5 / math.sqrt(p[0].numel())))
            self.teach.requires_grad_(False)
        many = {"connected": 8192, "convolution": 4096, "transformer": 8192 // LENGTH}[family]
        few = 2048 // LENGTH if family == "transformer" else 2048
        self.val, self.exam = self.examples("validation", many), self.examples("examination", few)
        self.clean, self.digests, self.held = [], {}, {}
        model, opt = new_run(cfg, seed)
        for step in range(T + 1):
            self.step(model, opt, step, 0)
            if step in HELD:
                self.held[step] = state(model, opt)
                self.digests[step] = digest(*self.held[step])
            if step and step % EVERY == 0:
                self.clean.append([step, step, loss_on(model, self.val)])
        self.target = average(self.clean[-5:])
        self.improves = 1 - self.target / average([x for x in self.clean if x[0] <= R][-5:])
        after = [x for x in self.clean if x[0] > R]
        self.needed = next(after[i - 1][0] for i in range(5, len(after) + 1) if self.recovered(after[:i]))
        self.other = None
        if self.improves >= 0.05:  # going on with other data must need about as many steps
            self.other = self.go_on(self.held[R], R, self.needed + 60)
        lost = self.other and self.lost(self.other)
        self.fit = lost is not None and abs(lost) <= 60

    def examples(self, name: str, n: int):
        g = torch.Generator().manual_seed(number(f"{self.name}|{name}"))
        cfg = self.cfg
        if cfg["family"] == "transformer":
            s = torch.randint(0, cfg["classes"], (n, LENGTH + 1), generator=g)
            u = torch.rand(n, LENGTH + 1, 1, generator=g)
            for i in range(2, LENGTH + 1):
                s[:, i] = (u[:, i] > self.table[s[:, i - 2], s[:, i - 1]]).sum(1).clamp_max(cfg["classes"] - 1)
            return s[:, :-1].clone(), s[:, 1:].clone()
        x = torch.randn(*((n, cfg["inputs"]) if cfg["family"] == "connected" else (n, 1, 8, 8)), generator=g)
        return x, self.teach(x).argmax(1)

    def step(self, model, opt, step: int, stream: int, fault=None) -> None:
        """One training step. Stream 0: the data of the run, 1: the new data after going back."""
        x, y = self.examples(f"{stream}|{step}", self.cfg["batch"])
        lr = planned_lr(self.cfg, step)
        if fault:  # (kind, strength), acts on this step only
            kind, strength = fault
            g = torch.Generator().manual_seed(number(f"{self.name}|{kind.name}|{step}"))
            with torch.no_grad():
                x, y = kind.batch(x, y, self.cfg["classes"], strength, g)
                lr = kind.before(model, opt, lr, strength, g)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad()
        loss_of(model(x), y).backward()
        if fault:
            with torch.no_grad():
                kind.gradients(model, strength, g)
        if self.cfg["clip"]:
            nn.utils.clip_grad_norm_(model.parameters(), self.cfg["clip"])
        opt.step()

    def go_on(self, start: tuple, step: int, most: int = END) -> list:
        """Losses after going on after `step` with new data: [steps executed in all, step of the model, loss]."""
        model, opt = new_run(self.cfg, self.seed)
        model.load_state_dict(start[0])
        opt.load_state_dict(copy.deepcopy(start[1]))
        losses: list = []
        for n in range(1, most - R + 1):
            step += 1
            self.step(model, opt, step, 1)
            if step % EVERY == 0:
                losses.append([R + n, step, loss_on(model, self.val)])
                if self.recovered(losses):
                    break
        return losses

    def recovered(self, losses: list) -> bool:
        five = losses[-5:]
        return len(five) == 5 and None not in [x[2] for x in five] and average(five) <= self.target

    def lost(self, losses: list) -> int | None:
        return losses[-1][0] - self.needed if self.recovered(losses) else None


def fit_world(family: str, seed: int) -> World:
    """The first drawn world of this seed that is fit to measure."""
    for attempt in range(60):
        world = World(family, seed, attempt)
        if world.fit:
            return world
    raise RuntimeError(f"no fit world for {family} {seed}")
