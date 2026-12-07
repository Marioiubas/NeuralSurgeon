# NeuralSurgeon

**A flight recorder and diagnostician for neural network training.** Wrap your training loop, and NeuralSurgeon records every layer's activations, gradients, weights and optimizer state, then tells you *what* went wrong, *where* it started and *what to try*.

```python
from neuralsurgeon import inspect

with inspect(model, optimizer=opt):
    train(model, dataset)
```

```
[neuralsurgeon] step 21: eval mode during training {'module': '<root>'}
[neuralsurgeon] run 'my-run': 300 steps
  ✖ [error] Optimizer steps run while the model is in eval mode  (step 21, <root>)
      try: Call model.train() at the start of each training epoch/iteration
[neuralsurgeon] inspect it with:  neuralsurgeon open runs
```

![NeuralSurgeon UI](docs/screenshot.png)

Status: **Phase 0** of [VISION.md](VISION.md): capture, diagnosis, a local UI, and a CI check. Replay, checkpoint diff and live surgery come next.

## Install

```bash
pip install -e .          # from a clone; needs torch, numpy, pyarrow
```

The UI is prebuilt in `neuralsurgeon/ui_dist`, so you don't need Node to use it.

## What it detects

| Detector | Catches |
|---|---|
| `nonfinite` | First NaN/Inf, localized in **execution order** (forward by depth → loss → backward → update), so the origin is separated from the tensors it spread to |
| `exploding_gradients` | Gradient-norm spikes against a rolling baseline, plus sustained growth; finds the layer that blew up first |
| `vanishing_gradients` | Gradient RMS collapsing toward the input; names the steepest drop and links it to dead units when that is the cause |
| `dead_units` | ReLU-family units that never fire for any input in the batch |
| `saturation` | Sigmoid/tanh outputs stuck at their bounds |
| `grads_not_cleared` | Missing `zero_grad()`: gradients still present at the first backward after a step |
| `eval_mode_during_training` | `optimizer.step()` while the model (or a Dropout/BatchNorm) is in eval mode |
| `params_without_grad` | Parameters in the optimizer that never receive a gradient (`.detach()`, unused modules) |
| `loss_dynamics` | Loss spikes, divergence, no progress |
| `update_ratio` | Per-step update/weight norm far above ~1e-3 |
| `adam_eps` | Adam's eps dominating the denominator, which silently slows a layer down |

After the first NaN, every statistic is meaningless, so all detectors except `nonfinite` only look at the run before it.

You can add your own detector:

```python
import neuralsurgeon as ns

@ns.detector(severity="warning")
def residual_growth(run):
    steps, rms = run.series("blocks.11", "rms")
    if rms[-1] > 10 * rms[0]:
        return "Residual stream RMS grew more than 10x"
```

## The bug zoo

`neuralsurgeon zoo` runs small training scripts with deliberately planted bugs and checks that each one is diagnosed. The healthy script must produce no warnings. The test suite runs the zoo too.

```
PASS  healthy              expected=nothing
PASS  exploding_lr         expected=exploding_gradients
PASS  vanishing_sigmoid    expected=vanishing_gradients
PASS  dead_relu            expected=dead_units
PASS  missing_zero_grad    expected=grads_not_cleared
PASS  eval_mode            expected=eval_mode_during_training
PASS  nan_loss             expected=nonfinite
PASS  detached_branch      expected=params_without_grad

8/8 bugs diagnosed correctly
```

## Command line

```bash
neuralsurgeon open runs                       # UI at http://127.0.0.1:7777
neuralsurgeon analyze runs/my-run             # print findings (--json, --fail-on error)
neuralsurgeon check train.py --steps 200      # CI: run any script N steps, exit 1 on findings
neuralsurgeon check train.py -- --lr 0.1      # arguments after -- go to the script
neuralsurgeon zoo                             # bug zoo benchmark
neuralsurgeon ls runs
```

`check` needs no changes to the script. It attaches at the first `optimizer.step()` by finding the module that owns the optimizer's parameters.

## Python API

```python
import neuralsurgeon as ns

with ns.inspect(model, opt, run="gpt-small", runs_dir="runs",
                stats_every=1,      # record tensor stats every N steps
                hist_every=50,      # log-scale histograms every N steps
                weight_every=10,    # weights + Adam state every N steps
                update_every=10,    # update/weight ratio every N steps
                capture=("act", "act_grad", "grad", "weight", "update", "opt"),
                halt_on_nonfinite=False) as session:
    for batch in loader:
        loss = model(batch).loss          # .loss outputs and scalar outputs are captured automatically
        ns.log(loss=loss, acc=acc)        # or log scalars yourself
        loss.backward(); opt.step(); opt.zero_grad()

run = ns.open("runs/gpt-small")
run.findings()
run.series("blocks.3.mlp.fc2.weight", "rms")         # (steps, values)
tensors, steps, matrix = run.matrix("grad", "rms")   # layer x step
run.scalar("loss"); run.hist("blocks.3.mlp", step=500)
```

- Steps are detected from `optimizer.step()`. Without an `optimizer` argument, any optimizer that owns the model's parameters is picked up.
- For inference, call `ns.step()` yourself.
- Gradient accumulation is handled: the micro-batches of one step are combined exactly.

## How it works

- **Capture:** forward hooks on leaf modules (activations), tensor hooks on their outputs (activation gradients), and optimizer pre/post hooks (parameter gradients, weights, updates, Adam state).
  - Each tensor is reduced on its own device to one small vector (sum, sum of squares, min/max, nonzero count, plus extras such as dead units).
  - All vectors are stacked and copied to the host **once per step**. Derived stats are computed on the host.
- **Store:** one directory per run: Parquet stats (long format: step, tensor, stats), histograms, scalars, `events.jsonl` and `findings.json`. A background thread writes the files. See `neuralsurgeon/store.py` for the layout.
- **UI:** React with Canvas `ImageData` heatmaps (one pixel per cell, so thousands of layers × steps stay fast), served by a small standard-library HTTP server.

### Overhead

`python benchmarks/overhead.py` (2.1M-parameter MLP, batch 256, **CPU**):

| config | ms/step | overhead |
|---|---|---|
| off | 20.3 | — |
| default (every step, all tensors) | 38.3 | +88% |
| `capture` without activation grads | 29.6 | +46% |
| `stats_every=10` | 21.4 | +5% |

On CPU the reductions compete with training for the same cores, so this is the worst case. GPU numbers aren't measured yet; run the benchmark with `--device cuda`. For long runs, use `stats_every`.

## Development

```bash
pip install -e ".[dev]" && pytest -q
cd ui && npm install && npm run dev     # proxies /api to `neuralsurgeon open --no-browser`
cd ui && npm run build                  # rebuilds neuralsurgeon/ui_dist (commit it)
```

## Known limitations (Phase 0)

- PyTorch only. Hooks on `torch.compile`d modules and FSDP/DeepSpeed aren't tested yet.
- With several optimizers (for example GANs), steps are counted on the first optimizer that steps.
- `frac_nonfinite` is 1.0 when a tensor contains any NaN/Inf. Pass `exact_nonfinite=True` for exact fractions (costs one extra pass per tensor).
- Analysis runs when the run closes and on `neuralsurgeon analyze`, not continuously during training (except the immediate NaN alert).
