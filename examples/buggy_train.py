"""A training script with a classic bug, for `neuralsurgeon check`.

    neuralsurgeon check examples/buggy_train.py --steps 100

The script never calls model.train() after evaluating, so dropout is off
for the rest of training. `check` attaches to the script without any changes
to it and exits non-zero.
"""

import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
x = torch.randn(1024, 16)
y = (x.sum(1) > 0).long()
model = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 2))
opt = torch.optim.SGD(model.parameters(), lr=0.1)


def evaluate():
    model.eval()
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()


for step in range(300):
    i = (step * 32) % len(x)
    loss = F.cross_entropy(model(x[i : i + 32]), y[i : i + 32])
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step == 20:
        print("accuracy", evaluate())  # bug: model stays in eval mode afterwards
