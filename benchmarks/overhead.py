"""Measure the recorder's overhead per training step.

    python benchmarks/overhead.py [--device cuda] [--steps 100]

Trains the same model with and without `inspect()` and reports ms/step.
"""

import argparse
import tempfile
import time

import torch
import torch.nn.functional as F
from torch import nn

import neuralsurgeon as ns


def make(width, depth, device):
    torch.manual_seed(0)
    layers = []
    for _ in range(depth):
        layers += [nn.Linear(width, width), nn.GELU(), nn.LayerNorm(width)]
    return nn.Sequential(*layers, nn.Linear(width, 10)).to(device)


def bench(args, **inspect_kw):
    m = make(args.width, args.depth, args.device)
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    x = torch.randn(args.batch, args.width, device=args.device)
    y = torch.randint(0, 10, (args.batch,), device=args.device)

    def train(n):
        for _ in range(n):
            loss = F.cross_entropy(m(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if args.device == "cuda":
            torch.cuda.synchronize()

    train(5)
    t = time.perf_counter()
    if inspect_kw is not None and inspect_kw.get("off"):
        train(args.steps)
    else:
        with tempfile.TemporaryDirectory() as d, ns.inspect(m, opt, runs_dir=d, verbose=False, analyze=False, **inspect_kw):
            train(args.steps)
    return (time.perf_counter() - t) / args.steps * 1000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--batch", type=int, default=256)
    args = p.parse_args()
    configs = {
        "off": {"off": True},
        "default": {},
        "stats_every=10": {"stats_every": 10},
        "no act grads": {"capture": ("act", "grad", "weight", "update", "opt")},
    }
    base = None
    n = sum(p.numel() for p in make(args.width, args.depth, "cpu").parameters())
    print(f"model: {n / 1e6:.1f}M params, batch {args.batch}, device {args.device}")
    for name, kw in configs.items():
        ms = min(bench(args, **kw) for _ in range(2))
        base = base or ms
        print(f"  {name:<16} {ms:7.1f} ms/step   overhead {100 * (ms / base - 1):+6.1f}%")


if __name__ == "__main__":
    main()
