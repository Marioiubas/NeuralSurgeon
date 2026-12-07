"""Time travel end to end: record a run that blows up, find the first bad step,
check that replay matches the recording, and test a fix from a snapshot.

python examples/replay.py
neuralsurgeon open runs      # the original run and its replays side by side

The replay contract:
- Steps are 0-based: the first optimizer.step() is step 0.
- Snapshots are opt-in: pass snapshot_every=N to inspect(). A snapshot at
  step k holds the state after step k.
- batch_at(k) must return the batch step k used, and train_step must do what
  the loop did. bisect() checks one step first and raises ReplayMismatchError
  if it does not match the recording.
- Runs recorded through the Lightning or Hugging Face integrations cannot be
  replayed: the Trainer owns the loop, so there is no train_step to call.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

import neuralsurgeon as ns

torch.manual_seed(0)
x = torch.randn(1024, 32) * 3
y = (x[:, :8].sum(1) > 0).long() + 2 * (x[:, 8:16].sum(1) > 0).long()
BS = 64


def batch_at(step):
    """The batch that step `step` used: a fixed, unshuffled order."""
    j = (step * BS) % len(x)
    return x[j : j + BS], y[j : j + BS]


def train_step(model, opt, batch):
    xb, yb = batch
    loss = F.cross_entropy(model(xb), yb)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss


def make():
    torch.manual_seed(0)
    hidden = [m for _ in range(3) for m in (nn.Linear(128, 128), nn.ReLU())]
    model = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), *hidden, nn.Linear(128, 4))
    return model, torch.optim.SGD(model.parameters(), lr=3.0, momentum=0.9)  # far too high


# 1. Record. The learning rate is too high, so the run goes NaN.
model, opt = make()
with ns.inspect(model, opt, run="replay-demo", snapshot_every=3, keep_snapshots=100, analyze=False) as s:
    for step in range(60):
        loss = train_step(model, opt, batch_at(step))
        if not torch.isfinite(loss):
            break
run = ns.Run(s.path)
print(f"recorded {run.num_steps} steps; first non-finite step: {run.first_nonfinite_step()}")

# 2. Replay. A fresh model and optimizer: the snapshots overwrite their state.
model, opt = make()
rp = ns.Replay(s.path, model, opt, train_step, batch_at)
first = rp.snapshots[0] + 1
print(rp.verify(first, first + 3))  # bit-identical on CPU

bad = rp.bisect()
print(bad)

# 3. What if the learning rate had been lower from the first snapshot on? (By the
#    last good snapshot the weights are already huge, so a fix there comes too late.)
fix = rp.run(first, bad.step + 20, changes={"lr": 0.1})
finite = all(math.isfinite(v) for v in fix.losses.values())
print(f"with lr=0.1 from step {first}: {len(fix.losses)} steps, all finite: {finite}")
