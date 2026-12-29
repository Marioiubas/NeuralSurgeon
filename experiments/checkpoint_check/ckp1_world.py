"""CKP-1: worlds. Every case has its own network, task and settings, drawn from its seed."""

from __future__ import annotations

import copy
import hashlib
import itertools
import math
import random

import torch
import torch.nn.functional as F
from torch import nn

R, T, END, EVERY = 1500, 2500, 5000, 20  # decision, end of the undisturbed run, most executed steps, validation
HELD = tuple(range(600, R + 1, 100))
ACT = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}
OPT = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}


def number(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:15], 16)


def draw(seed: int, attempt: int) -> dict:
    r = random.Random(f"ckp1|{seed}|{attempt}")
    return {
        "inputs": r.choice((8, 16, 32)),
        "classes": r.choice((2, 4, 10)),
        "layers": r.choice((2, 3, 4)),
        "units": r.choice((64, 128, 256)),
        "act": r.choice(tuple(ACT)),
        "opt": r.choice(tuple(OPT)),
        "batch": r.choice((32, 64, 128)),
        "lr": r.choice((1e-4, 3e-4, 1e-3)),
        "plan": r.choice(("constant", "warm-up", "drop")),
        "drop_at": r.randrange(700, 1401),
    }


def planned_lr(cfg: dict, step: int) -> float:
    """constant; or 100 steps of warm-up, then falling to a tenth at step 2,500; or a drop to a tenth at one step."""
    if cfg["plan"] == "drop":
        return cfg["lr"] * (0.1 if step >= cfg["drop_at"] else 1)
    if cfg["plan"] == "warm-up":
        if step < 100:
            return cfg["lr"] * (step + 1) / 100
        return cfg["lr"] * (0.55 + 0.45 * math.cos(math.pi * min(1, (step - 100) / (T - 100))))
    return cfg["lr"]


def network(cfg: dict) -> nn.Sequential:
    sizes = [cfg["inputs"]] + [cfg["units"]] * cfg["layers"]
    parts: list = []
    for a, b in itertools.pairwise(sizes):
        parts += [nn.Linear(a, b), ACT[cfg["act"]]()]
    return nn.Sequential(*parts, nn.Linear(sizes[-1], cfg["classes"]))


def new_run(cfg: dict, seed: int):
    torch.manual_seed(seed)
    model = network(cfg)
    return model, OPT[cfg["opt"]](model.parameters(), lr=cfg["lr"])


def state(model, opt) -> tuple:
    return copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())


def digest(model, opt) -> str:
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().numpy().tobytes())
        for k in ("exp_avg", "exp_avg_sq", "step"):
            h.update(opt.state[p][k].numpy().tobytes())
    return h.hexdigest()


def loss_on(model, xy) -> float | None:
    with torch.no_grad():
        v = F.cross_entropy(model(xy[0]), xy[1]).item()
    return v if math.isfinite(v) else None


def average(five: list) -> float:
    a, b, c, d, e = (x[2] for x in five)
    return (a + b + c + d + e) / 5


class World:
    """A drawn world and its undisturbed run. `fit` says whether it can be used to measure."""

    def __init__(self, seed: int, attempt: int):
        torch.set_num_threads(1)
        self.seed, self.attempt, self.cfg = seed, attempt, draw(seed, attempt)
        cfg, g = self.cfg, torch.Generator().manual_seed(number(f"ckp1|{seed}|{attempt}|teacher"))
        self.teach = nn.Sequential(nn.Linear(cfg["inputs"], 64), nn.Tanh(), nn.Linear(64, cfg["classes"]))
        with torch.no_grad():
            for p in self.teach.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * (1.5 / math.sqrt(p.shape[-1])))
        self.teach.requires_grad_(False)
        self.val, self.exam = self.examples("validation", 8192), self.examples("examination", 2048)
        self.clean, self.digests, self.held, self.record = [], {}, {}, []
        model, opt = new_run(cfg, seed)
        for step in range(T + 1):
            if step in HELD:
                self.held[step], self.digests[step] = state(model, opt), digest(model, opt)
            if step and step % EVERY == 0:
                self.clean.append([step, step, loss_on(model, self.val)])
            if step < T:
                self.step(model, opt, step, 0, self.record if step < R else None)
        self.target = average(self.clean[-5:])
        at_r = average([x for x in self.clean if x[0] <= R][-5:])
        self.improves = 1 - self.target / at_r
        after = [x for x in self.clean if x[0] > R]
        self.needed = next(after[i - 1][0] for i in range(5, len(after) + 1) if self.recovered(after[:i]))
        self.other = self.lost(self.go_on(self.held[R], R)) if self.improves >= 0.05 else None
        self.fit = self.other is not None and abs(self.other) <= 60

    def examples(self, name: str, n: int):
        g = torch.Generator().manual_seed(number(f"ckp1|{self.seed}|{self.attempt}|{name}"))
        x = torch.randn(n, self.cfg["inputs"], generator=g)
        return x, self.teach(x).argmax(1)

    def batch(self, stream: int, step: int):
        """Stream 0 is the data of the run, stream 1 the new data after going back."""
        g = torch.Generator().manual_seed(number(f"ckp1|{self.seed}|{self.attempt}|{stream}|{step}"))
        x = torch.randn(self.cfg["batch"], self.cfg["inputs"], generator=g)
        return x, self.teach(x).argmax(1)

    def step(self, model, opt, step: int, stream: int, record: list | None = None, fault=None) -> None:
        """One training step. `fault` = (kind, strength) acts on this step only."""
        x, y = self.batch(stream, step)
        lr = planned_lr(self.cfg, step)
        if fault:
            kind, strength = fault
            g = torch.Generator().manual_seed(number(f"ckp1|{self.seed}|{self.attempt}|{kind.name}|{step}"))
            with torch.no_grad():
                x, y = kind.batch(x, y, self.cfg["classes"], strength, g)
                lr = kind.before(model, opt, lr, strength, g)
        for group in opt.param_groups:
            group["lr"] = lr
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        if fault:
            with torch.no_grad():
                kind.gradients(model, strength, g)
        if record is not None:
            size = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in model.parameters()))
            record.append([loss.item(), size, lr, x.mean().item(), x.std().item()])
        opt.step()

    def go_on(self, start: tuple, step: int) -> list:
        """Losses after going on with new data: [steps executed in all, step of the model, loss]."""
        model, opt = new_run(self.cfg, self.seed)
        model.load_state_dict(start[0])
        opt.load_state_dict(copy.deepcopy(start[1]))
        losses: list = []
        for n in range(1, END - R + 1):
            self.step(model, opt, step, 1)
            step += 1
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


def fit_world(seed: int) -> World:
    """The first drawn world of this seed that is fit to measure."""
    for attempt in range(50):
        world = World(seed, attempt)
        if world.fit:
            return world
    raise RuntimeError(f"no fit world for seed {seed}")
