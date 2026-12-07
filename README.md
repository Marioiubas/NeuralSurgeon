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

Status: **Phases 1–3** of [VISION.md](VISION.md): capture, 17 detectors, a black box, snapshots, a local UI, a CI check, Lightning / Hugging Face integrations, time travel (exact replay, bisect to the first bad step, counterfactual re-runs), checkpoint diff, and live surgery on running training. Scale (FSDP, memory forecasting, WebGPU views, MCP server) comes next.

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
| `loss_sign` | Loss negative and falling without bound: the objective has the wrong sign |
| `loss_at_chance` | Loss stuck at ln(#classes): labels misaligned with inputs, or nothing learned |
| `repeated_batch` | The same batch fed every step (for example `next(iter(loader))` inside the loop) |
| `input_scale` | Inputs that aren't normalized |
| `activation_growth` | Hidden activations growing by orders of magnitude during training |
| `precision_headroom` | fp16/fp8 tensors approaching the dtype's maximum |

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
PASS  shuffled_labels      expected=loss_at_chance
PASS  repeated_batch       expected=repeated_batch
PASS  flipped_loss_sign    expected=loss_sign
PASS  fp16_unscaled_inputs expected=precision_headroom

12/12 bugs diagnosed correctly
```

## Command line

```bash
neuralsurgeon open runs                       # UI at http://127.0.0.1:7777
neuralsurgeon analyze runs/my-run             # print findings (--json, --fail-on error)
neuralsurgeon check train.py --steps 200      # CI: run any script N steps, exit 1 on findings
neuralsurgeon check train.py -- --lr 0.1      # arguments after -- go to the script
neuralsurgeon zoo                             # bug zoo benchmark
neuralsurgeon diff a.pt b.pt                  # what changed between two checkpoints
neuralsurgeon diff runs/my-run@1000 runs/my-run@2000   # ...or two snapshots of a run
neuralsurgeon surgery runs/my-run                     # status of a running run
neuralsurgeon surgery runs/my-run clip max_norm=1.0   # change it while it trains
neuralsurgeon ls runs
```

`check` needs no changes to the script. It attaches at the first `optimizer.step()` by finding the module that owns the optimizer's parameters.

## Integrations

```python
# Lightning
from neuralsurgeon.integrations.lightning import NeuralSurgeonCallback
trainer = L.Trainer(callbacks=[NeuralSurgeonCallback()])

# Hugging Face transformers.Trainer
from neuralsurgeon.integrations.huggingface import NeuralSurgeonCallback
trainer = Trainer(model=model, args=args, train_dataset=ds, callbacks=[NeuralSurgeonCallback()])
```

Runs go to `<default_root_dir or output_dir>/neuralsurgeon`. Both callbacks pass their keyword arguments to `inspect()`. Only rank 0 records.

## Black box and snapshots

When a NaN/Inf first appears, the inputs of the last `blackbox_steps` steps (4 by default), including the bad step's, are saved to `blackbox/`. With `snapshot_every=N`, the model, optimizer and RNG state are saved every N steps (the last `keep_snapshots` are kept). Restoring a snapshot reproduces the following steps exactly, which the tests check.

```python
run = ns.open("runs/my-run")
bb = run.blackbox()                    # {"step", "where", "batches": [{"step", "args", "kwargs"}], ...}
run.snapshots()                        # [1000, 2000, 3000]
run.load_snapshot(2500, model=model, optimizers=opt)   # loads step 2000 + RNG state
```

## Time travel: replay, bisect, what-if

With snapshots, NeuralSurgeon can rewind training. You give it one training step and a way to get the batch for step *k*:

```python
def train_step(model, opt, batch):
    x, y = batch
    loss = F.cross_entropy(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
    return loss

rp = ns.Replay("runs/my-run", model, opt, train_step, batch_at=lambda k: dataset[k])
bad = rp.bisect()                                   # binary search over snapshots, then step by step
# BisectResult(step=15, last_good_snapshot=12, ...)
fix = rp.run(bad.last_good_snapshot + 1, bad.step + 50, changes={"lr": 0.1})
clip = rp.run(bad.last_good_snapshot + 1, bad.step + 50, changes={"clip_grad_norm": 1.0})
print(ns.timetravel.compare(fix, clip))
```

`changes` takes `lr`, `lr_scale`, `clip_grad_norm`, `freeze` (parameter-name prefixes), `weight_decay`, or `fn(model, optimizers)` returning an undo function. Each replay is recorded at full detail (histograms every step, exact NaN counts) as a child run under `runs/my-run/replays/`, so it shows up in the UI next to the original. Replay without changes reproduces the original losses bit-for-bit on CPU; on GPU this needs deterministic kernels.

## Live surgery

A run being recorded can be changed while it trains, without a restart: from the UI, from another terminal, or from code.

![Reviving dead units from a finding](docs/surgery.png)

The run above has every unit of layer `3` dead, so the loss is stuck at ln(4). While it runs, the finding offers **Revive dead units**. One click re-initializes them (ReDo: fresh incoming weights, zero outgoing weights, so the output doesn't jump) and the loss starts falling.

```bash
neuralsurgeon surgery runs/my-run lr_scale value=0.1 params=encoder.layer.11   # per-layer LR
neuralsurgeon surgery runs/my-run freeze params=embeddings
neuralsurgeon surgery runs/my-run clip max_norm=1.0
neuralsurgeon surgery runs/my-run reinit_dead module=mlp.act
neuralsurgeon surgery runs/my-run fp32 module=attn.softmax                      # under autocast
neuralsurgeon surgery runs/my-run capture steps=50                              # full detail for 50 steps
neuralsurgeon surgery runs/my-run undo id=s2
neuralsurgeon surgery runs/my-run stop                                          # snapshot, then exit cleanly
```

```python
ns.surgery.send("runs/my-run", {"op": "lr", "value": 1e-4})   # from any process
session.surgeon.apply({"op": "freeze", "params": ["backbone"]})  # in process, between steps
```

| op | effect |
|---|---|
| `lr`, `weight_decay` | set the value in every param group (`groups=` to pick some) |
| `lr_scale` | multiply the *update* of the selected parameters. Works with any optimizer and composes with LR schedulers. |
| `freeze` / `unfreeze` | the selected parameters stop changing / resume |
| `clip` | clip the gradient norm of the selected parameters before each step |
| `reinit_dead` | revive the dead units of a ReLU-family module on the next batch |
| `fp32` | run a module in float32 under autocast |
| `capture` | record histograms, weights and updates every step for a while |
| `snapshot`, `stop` | save a snapshot now; save one and leave the `inspect()` block (Lightning and HF callbacks stop the trainer) |
| `undo` | revert an earlier intervention by id |

How it works: the run reads JSON commands from `<run>/control/inbox/` at step boundaries (a directory poll every 0.25 s; the cost is below measurement noise). Every command is applied between two steps and logged as a `surgery` event on the run's timeline. Replay applies logged interventions again at the same steps, so a run with surgery still replays bit-for-bit, which the tests check. While a run is live, the UI refreshes every 2 s and re-runs the detectors as data arrives, and findings that surgery can address get a button.

## Checkpoint diff

```python
rep = ns.diff("ckpt_10k.pt", "ckpt_20k.pt", model=MyNet(), probe=val_loader)
print(rep.summary())
```

```
  Most changed parameters (of 8):
    parameter                            rel.change   cosine  norm B/A  update rank
    6.weight                                   1.26   0.9064     2.099        3.7/4
    4.weight                                   1.01   0.7463     1.499      13.9/64
  Representation similarity (linear CKA, 1 = same up to rotation/scale):
    6 (Linear)                            0.063 █
    1 (ReLU)                              0.736 ███████████████
  Units that died / came back:
    5 (ReLU)                             died 4, revived 1 of 64
  Behaviour on the probe set:
    examples: 512, prediction agreement: 23.6%
    accuracy A 22.5% -> B 93.6%  (fixed 369, broke 5)
```

- **Weights:** relative change, cosine, norm ratio, effective rank before/after, and the effective rank of the update itself. Updates with an effective rank under 10% of the maximum are listed (typical of fine-tuning, or of a single feature being learned).
- **Representations** (needs `model` and `probe`): linear CKA per leaf module.
- **Units:** ReLU-family units that died or came back.
- **Behaviour:** prediction agreement, and with labels, accuracy of each checkpoint plus the indices of examples that were fixed or broken.

Inputs can be modules, state dicts, `.pt` files (raw state dicts or dicts with a `model`/`state_dict` key) or `run@step` snapshot specs. SVD metrics are skipped for matrices larger than 2048 on a side.

## Python API

```python
import neuralsurgeon as ns

with ns.inspect(model, opt, run="gpt-small", runs_dir="runs",
                stats_every=1,      # record tensor stats every N steps
                hist_every=50,      # log-scale histograms every N steps
                weight_every=10,    # weights + Adam state every N steps
                update_every=10,    # update/weight ratio every N steps
                capture=("act", "act_grad", "grad", "weight", "update", "opt"),
                halt_on_nonfinite=False,
                blackbox_steps=4,   # inputs kept for the black box
                snapshot_every=None) as session:
    for batch in loader:
        loss = criterion(model(x), y)     # the loss is captured from the tensor you call backward() on
        ns.log(acc=acc)                   # log any other scalars (ns.log(loss=...) takes precedence)
        loss.backward(); opt.step(); opt.zero_grad()

run = ns.open("runs/gpt-small")
run.findings()
run.series("blocks.3.mlp.fc2.weight", "rms", kind="grad")   # kind: act, act_grad, grad, weight, update, opt
tensors, steps, matrix = run.matrix("grad", "rms")   # layer x step
run.scalar("loss"); run.hist("blocks.3.mlp", step=500)
```

- Steps are detected from `optimizer.step()`. Without an `optimizer` argument, any optimizer that owns the model's parameters is picked up.
- For inference, call `ns.step()` yourself.
- Gradient accumulation is handled: the micro-batches of one step are combined exactly.

## How it works

- **Capture:** forward hooks on leaf modules (activations), the model's input and output, tensor hooks on outputs (activation gradients), and optimizer pre/post hooks (parameter gradients, weights, updates, Adam state). `optimizer.step(closure)` is supported: gradients are read after the closure runs.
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

## Known limitations

- PyTorch only. Hooks on `torch.compile`d modules and FSDP/DeepSpeed aren't tested yet.
- While a session is active, `torch.Tensor.backward` is wrapped to capture the loss. It is restored on exit.
- With several optimizers (for example GANs), steps are counted on the first optimizer that steps.
- `frac_nonfinite` is 1.0 when a tensor contains any NaN/Inf. Pass `exact_nonfinite=True` for exact fractions (costs one extra pass per tensor).
- Surgery is applied at step boundaries, so a command waits for the current step to finish. With closure-based optimizers (LBFGS), `clip` and `lr_scale` aren't supported. `lr` is overwritten by an LR scheduler on its next step; use `lr_scale` with schedulers.
- Replay needs `batch_at(step)` to return the same batch the original run used; data loaders with shuffling must be seeded per epoch.
- Analysis runs when the run closes and on `neuralsurgeon analyze`, not continuously during training (except the immediate NaN alert).
