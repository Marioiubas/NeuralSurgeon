"""Minimal example: record a small training run, then open the UI.

python examples/quickstart.py
neuralsurgeon open runs
"""

import torch
import torch.nn.functional as F
from torch import nn

import neuralsurgeon as ns

torch.manual_seed(0)
x = torch.randn(2048, 32)
y = (x[:, :8].sum(1) > 0).long() + 2 * (x[:, 8:16].sum(1) > 0).long()

model = nn.Sequential(
    nn.Linear(32, 128),
    nn.GELU(),
    nn.Linear(128, 128),
    nn.GELU(),
    nn.Linear(128, 4),
)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

with ns.inspect(model, opt, run="quickstart"):
    for _epoch in range(10):
        for i in range(0, len(x), 64):
            xb, yb = x[i : i + 64], y[i : i + 64]
            loss = F.cross_entropy(model(xb), yb)
            ns.log(loss=loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
