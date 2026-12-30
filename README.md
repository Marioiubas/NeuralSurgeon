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
  ✖ [error] Optimizer steps run while the model is in eval mode  (step 21, <root>)  [eval_mode_during_training]
      At step 21 (279 steps in total), '<root>' was in eval mode during optimizer.step().
      try: Call model.train() at the start of each training epoch/iteration
[neuralsurgeon] inspect it with:  neuralsurgeon open runs
```

![NeuralSurgeon UI](https://raw.githubusercontent.com/Marioiubas/NeuralSurgeon/main/docs/screenshot.png)

**Status: pre-release.** Licensed under [Apache-2.0](https://github.com/Marioiubas/NeuralSurgeon/blob/main/LICENSE). No version is on PyPI yet; release candidates go to TestPyPI first. Until 0.1.0 is out, install from a clone.

- **Core:** recording, 26 detectors, the CLI and `check`, the local UI, the black box, snapshots, time travel (exact replay, bisect to the first bad step), checkpoint diff, and Lightning / Hugging Face integrations.
- **Experimental, with no stability promise yet:** live surgery, `experiment()`, DDP recording, the memory forecast, fine-tuning (`ns.tune`), and surgery through MCP.
- **What stays the same:** the core Python API and the run format, as [docs/STABILITY.md](https://github.com/Marioiubas/NeuralSurgeon/blob/main/docs/STABILITY.md) says.

See [docs/ROADMAP.md](https://github.com/Marioiubas/NeuralSurgeon/blob/main/docs/ROADMAP.md) for what comes next.

## Try it in a minute

```bash
git clone https://github.com/Marioiubas/NeuralSurgeon && cd NeuralSurgeon
pip install -e .                                            # needs torch, numpy, pyarrow
neuralsurgeon check examples/buggy_train.py --steps 100     # names the bug, exits 1
python examples/quickstart.py && neuralsurgeon open runs    # a clean run, then the UI
```

`check` runs any training script unchanged and fails, like a test, when it finds a problem: put it in CI.

## Install

```bash
pip install -e .                    # from a clone
pip install -e ".[lightning]"       # or [huggingface]: integrations
```

The UI is prebuilt in `neuralsurgeon/ui_dist`, so you don't need Node to use it.

Supported: Python 3.10–3.13, torch 2.1 or newer, NumPy 1.24+, pyarrow 14+. CI tests the oldest of these (torch 2.1, NumPy 1.24, pyarrow 14) and current releases, on CPU.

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
| `lr_jump` | A learning rate that held steady, then rose 5x or more in one step with no surgery to explain it (a broken schedule, a unit error) |
| `update_ratio` | Per-step update/weight norm far above ~1e-3 (experimental: no zoo case yet, see below) |
| `adam_eps` | Adam's eps dominating the denominator, which silently slows a layer down |
| `loss_sign` | Loss negative and falling without bound: the objective has the wrong sign |
| `loss_at_chance` | Loss stuck at ln(#classes): labels misaligned with inputs, or nothing learned |
| `repeated_batch` | The same batch fed every step (for example `next(iter(loader))` inside the loop) |
| `input_scale` | Inputs that aren't normalized |
| `activation_growth` | Hidden activations growing by orders of magnitude during training (experimental: no zoo case yet, see below) |
| `precision_headroom` | fp16/fp8 tensors approaching the dtype's maximum |
| `amp_scale` | A GradScaler whose loss scale stays below 1 (gradients overflow float16 even unscaled) or that keeps skipping steps |
| `overfitting` | Validation loss (logged as `eval/loss` or `val/loss`) climbs away from its minimum while training loss keeps falling |
| `ignored_labels` | Nearly every target label is `ignore_index` (-100): a masking bug leaves almost nothing to learn from |
| `padding_in_loss` | One token (usually padding) dominates the targets and nothing is ignored: the model is trained to predict padding |
| `unshifted_labels` | Labels equal the inputs at the same positions and the loss collapses to ~0: the model copies its input instead of predicting the next token |
| `lost_records` | Steps, events or snapshots that could not be written (disk full or too slow), so the record has gaps |
| `memory_pressure` | GPU memory peak above 90% of the device, with the breakdown of where it goes |
| `rank_desync` | DDP replicas whose gradients or weights differ: gradients not averaged, or ranks out of sync (experimental) |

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

`neuralsurgeon zoo` runs small training scripts with deliberately planted bugs and checks that each one is diagnosed. It also runs **healthy controls**: correct loops that use patterns a careless detector would flag (gradient accumulation, frozen parameters, a loss that legitimately goes negative, warmup and cosine decay with dropout). These must produce no warnings. The test suite runs the zoo too. Scoring is strict: a bug case passes only if its expected detector is the top-ranked finding and every other warning is a declared consequence of the bug (an exploding learning rate also produces NaNs); a crashed detector fails any case.

```
PASS  healthy                    expected=nothing                    clean
PASS  lr_schedule_jump           expected=lr_jump                    caught
PASS  exploding_lr               expected=exploding_gradients        caught
PASS  vanishing_sigmoid          expected=vanishing_gradients        caught
PASS  dead_relu                  expected=dead_units                 caught
PASS  missing_zero_grad          expected=grads_not_cleared          caught
PASS  eval_mode                  expected=eval_mode_during_training  caught
PASS  nan_loss                   expected=nonfinite                  caught
PASS  detached_branch            expected=params_without_grad        caught
PASS  shuffled_labels            expected=loss_at_chance             caught
PASS  repeated_batch             expected=repeated_batch             caught
PASS  flipped_loss_sign          expected=loss_sign                  caught
PASS  fp16_unscaled_inputs       expected=precision_headroom         caught
PASS  healthy_grad_accum         expected=nothing                    clean
PASS  healthy_frozen_backbone    expected=nothing                    clean
PASS  healthy_negative_loss      expected=nothing                    clean
PASS  healthy_warmup_cosine      expected=nothing                    clean
PASS  intended_overfit_one_batch expected=nothing                    clean
PASS  healthy_with_validation    expected=nothing                    clean
PASS  overfitting_small_dataset  expected=overfitting                caught
PASS  healthy_cnn                expected=nothing                    clean
PASS  dead_conv_channels         expected=dead_units                 caught
PASS  healthy_regression         expected=nothing                    clean
PASS  healthy_tiny_decoder       expected=nothing                    clean
PASS  saturated_tanh             expected=saturation                 caught
PASS  adam_eps_too_large         expected=adam_eps                   caught
PASS  unnormalized_inputs        expected=input_scale                caught (info)
PASS  healthy_hf_lm              expected=nothing                    clean
PASS  labels_not_shifted         expected=unshifted_labels           caught
PASS  padding_not_masked         expected=padding_in_loss            caught
PASS  healthy_padding_masked     expected=nothing                    clean
PASS  labels_all_masked          expected=ignored_labels             caught
PASS  healthy_amp                expected=nothing                    clean
PASS  amp_huge_loss_weight       expected=amp_scale                  caught
PASS  disk_full                  expected=lost_records               caught

bugs caught as the top finding, no unexplained warnings: 22/22
healthy controls with no warnings: 13/13
35/35 passed under strict scoring
```

When a pattern is intended, declare it: `inspect(..., expect=["repeated_batch"])` (for example, when overfitting one batch on purpose) reports that detector's findings as info, marked "(expected)", instead of warnings. The zoo is small and synthetic: passing it shows the detectors work on clear cases, not that they have no false positives on real models.

## Command line

```bash
neuralsurgeon open runs                       # prints http://127.0.0.1:7777/?token=... (open that URL)
neuralsurgeon analyze runs/my-run             # print findings (--json, --fail-on error)
neuralsurgeon check train.py --steps 200      # CI: run any script N steps, exit 1 on findings
neuralsurgeon check train.py -- --lr 0.1      # arguments after -- go to the script
neuralsurgeon zoo                             # bug zoo benchmark
neuralsurgeon diff a.pt b.pt                  # what changed between two checkpoints
neuralsurgeon diff runs/my-run@1000 runs/my-run@2000   # ...or two snapshots of a run
neuralsurgeon surgery runs/my-run                     # status of a running run
neuralsurgeon surgery runs/my-run clip max_norm=1.0   # change it while it trains
neuralsurgeon memory runs/my-run --batch 256 --budget 24GB   # memory breakdown and batch forecast
neuralsurgeon mcp runs                        # MCP server for coding agents (see below)
neuralsurgeon ls runs
```

The UI listens on 127.0.0.1 only. To use it from a remote training machine, forward the port over SSH and open the printed URL locally:

```bash
ssh -L 7777:127.0.0.1:7777 user@gpu-box
```

If port 7777 is taken, `neuralsurgeon open runs --port 0` picks a free one.

`check` needs no changes to the script. It attaches at the first `optimizer.step()` by finding the module that owns the optimizer's parameters.

The UI server only answers requests that carry its token, which `open` prints as part of the URL (as Jupyter does). That keeps other users on a shared machine out. `--token` sets it, `--no-token` turns it off. Files that need more than `weights_only` loading are refused unless you pass `--trust`. See [SECURITY.md](https://github.com/Marioiubas/NeuralSurgeon/blob/main/SECURITY.md).

## For coding agents (MCP)

`neuralsurgeon mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server. A coding agent can read your runs the way you read the UI: findings with causes and fixes, per-layer statistics, the loss curve, snapshot diffs. With `--allow-surgery`, it can also change a run while it trains.

```bash
claude mcp add neuralsurgeon -- neuralsurgeon mcp /abs/path/to/runs                   # read-only
claude mcp add neuralsurgeon -- neuralsurgeon mcp /abs/path/to/runs --allow-surgery   # can change live runs
```

| tool | what it returns |
|---|---|
| `list_runs` | runs and replays with status, steps and finding counts |
| `run_overview` | metadata, finding titles, loss summary, first NaN step, snapshots, replays, live status |
| `get_findings` | full diagnoses: evidence, causes, fixes, suggested surgery |
| `list_tensors`, `get_series`, `get_scalar` | recorded tensors; a statistic over steps, downsampled but keeping the extremes and the first NaN |
| `rank_tensors` | layers ranked by a statistic at a step ("which layer's gradient is largest at step 812?") |
| `diff_checkpoints` | what changed between two snapshots |
| `memory_forecast` | memory breakdown and the bytes needed at other batch sizes |
| `live_status`, `surgery` | a running job's state; change it at the next step (only with `--allow-surgery`) |
| `propose_intervention` | record a proposed change with its reason and evidence, and say whether the policy would allow it (works read-only) |
| `get_journal`, `get_policy` | every proposal, applied change and refusal for a run; the limits in force |

It uses only the standard library and speaks JSON-RPC over stdio. Run ids are resolved inside the runs directory, so the agent can't read other paths. Surgery is off unless you pass the flag, and its tool is marked destructive so clients can ask before using it.

**Supervised surgery.** `--policy policy.json` limits what the agent may do: which operations, the allowed range of each argument, which parameters (globs), and how many changes per run. Anything outside it is refused. Every proposal, change and refusal goes to `<run>/agent_journal.jsonl` with the agent's reason and evidence.

```json
{"ops": {"lr_scale": {"factor": [0.05, 1.0]}, "clip": {"max_norm": [0.1, 10.0]}, "resume": {}},
 "params": ["*lora_*"], "max_interventions": 3, "require_reason": true}
```

**Watch mode.** `ns.inspect(..., watch={"every": 10})` (or `ns.tune.lora(..., watch=...)`) runs the detectors on the live run every 10 steps. When a new error appears, training holds at the step boundary until the agent resumes it (or `timeout` seconds pass), so the agent's reaction time doesn't let the run go further. `live_status` shows the findings it is holding for. Options: `severity` (`"error"`), `pause` (`True`), `timeout` (600), `on_timeout` (`"continue"` or `"stop"`), `detectors`.

## Integrations

```python
# Lightning
from neuralsurgeon.integrations.lightning import NeuralSurgeonCallback

trainer = L.Trainer(callbacks=[NeuralSurgeonCallback()])

# Hugging Face transformers.Trainer
from neuralsurgeon.integrations.huggingface import NeuralSurgeonCallback

trainer = Trainer(model=model, args=args, train_dataset=ds, callbacks=[NeuralSurgeonCallback()])
```

Runs go to `<default_root_dir or output_dir>/neuralsurgeon`. Both callbacks pass their keyword arguments to `inspect()` (for example `NeuralSurgeonCallback(profile="light")`). Under DDP every rank records (see below).

## torch.compile

Pass the compiled model; names, snapshots and surgery use the module inside it, so a compiled run uses the same parameter names as an eager one (`0.weight`, not `_orig_mod.0.weight`).

By default a compiled model records parameter-level statistics only: gradients, weights, updates, optimizer state, the loss and memory. These come from optimizer hooks, which run outside the compiled graph, so the graph stays whole (CI checks for zero graph breaks). Per-layer activations need a hook inside every layer, which splits the graph at each one; ask for them with `capture=("act", "grad", ...)` when you need them.

On torch 2.1, the first compilation removes optimizer step hooks for every optimizer class (newer torch keeps them). NeuralSurgeon puts them back, the same way `Optimizer.__init__` installs them, so its own hooks, LR schedulers and yours keep working.

## Distributed training (DDP)

*Experimental: works and is tested, but the interface may change.*

Call `inspect()` on every rank, as you would call `DDP(...)`. Each rank records its own run, and the ranks agree on one directory:

```
runs/my-run/rank-0/
runs/my-run/rank-1/
...
```

- **Rank desync detector:** under data parallelism every rank must hold the same weights and, after the all-reduce, the same gradients. `rank_desync` compares the ranks and reports the first step and layer where they differ. Usual causes: a model that isn't wrapped in DDP, `no_sync()` on the last micro-batch, or a change (LR, scheduler step, weight edit) made on one rank only.
- **Surgery applies to every rank at the same step.** Send commands to the group directory (`neuralsurgeon surgery runs/my-run lr value=1e-4`). Rank 0 publishes each one through the process group's key-value store for a step two boundaries ahead, and every rank applies it there. If only some ranks are recording, surgery is refused, since changing one replica would desync the rest.
- **Integrations:** the Lightning and Hugging Face callbacks record every rank too; `all_ranks=False` records rank 0 only.
- **No collectives:** the ranks agree on the directory through the store, so a rank that never calls `inspect()` can't hang the others.

FSDP, tensor and pipeline parallelism aren't supported yet. Each rank sees its own shards, and the detectors don't know that.

## Memory: where it goes, and what fits

*Experimental: works and is tested, but the interface may change.*

Every `memory_every` steps (step 1, then every 200 in the `standard` profile; `0` turns it off) a session measures:

- **params, grads, optimizer state:** bytes of the tensors themselves, each storage counted once.
- **activations:** bytes autograd saves for backward during the forward pass, measured with `saved_tensors_hooks`. Weights are excluded and shared storages counted once. With gradient accumulation it keeps the largest micro-batch, since each one frees its activations in backward.
- **peak (CUDA):** `torch.cuda.max_memory_allocated` over the step, and the device's capacity.

A three-layer MLP (2.1M parameters, Adam, batch 64) on CPU:

```
$ neuralsurgeon memory runs/my-run --batch 1024 65536 --budget 1GB
memory at step 10 (batch 64)
  params             6.0 MiB
  grads              6.0 MiB
  optimizer         12.1 MiB
  activations      640.0 KiB
  per sample        10.0 KiB  (from the saved activations)
forecast (static + per sample x batch):
  batch     64:     24.8 MiB  fits
  batch   1024:     34.2 MiB  fits
  batch  65536:    664.2 MiB  fits
largest batch within 1.0 GiB: ~102380 (an estimate: keep a margin)
```

The forecast is linear in batch size. On CUDA it uses the measured peak minus the static part, which includes temporaries and the allocator; elsewhere it uses the saved activations, which undercounts temporaries. Treat it as an estimate. `GB` means 2^30 bytes, as GPU memory is quoted. If you use `saved_tensors_hooks` yourself (CPU offload, for example), activations aren't measured, so your hooks stay in effect.

## Black box and snapshots

When a NaN/Inf first appears, the inputs of the last `blackbox_steps` steps (4 by default), including the bad step's, are saved to `blackbox/`. With `snapshot_every=N`, the model, optimizer and RNG state are saved every N steps (the last `keep_snapshots` are kept). Restoring a snapshot reproduces the following steps exactly, which the tests check.

```python
run = ns.open("runs/my-run")
bb = run.blackbox()  # {"step", "where", "batches": [{"step", "args", "kwargs"}], ...}
run.snapshots()  # [1000, 2000, 3000]
run.load_snapshot(2500, model=model, optimizers=opt)  # loads step 2000 + RNG state
```

- **Schedulers and scalers:** pass `inspect(..., state={"sched": scheduler, "scaler": scaler})` so snapshots include LR schedulers, AMP grad scalers and anything else with `state_dict()`. Pass the same dict to `load_snapshot(state=...)` or `Replay(state=...)`. Call `scheduler.step()` after `optimizer.step()`: in the other order, which PyTorch warns about too, resuming is not exact. Nor is it if `scheduler.step()` is also called in iterations in which the optimizer does not step (gradients added up over 4 batches, the scheduler stepped after each): the state file has the scheduler's state from just before the next optimizer step.
- **A run that ended early:** `stop`, `max_steps` or an error can end a run after `optimizer.step()` and before `scheduler.step()`. If the scheduler stepped after every optimizer step until then, `load_snapshot(state=...)` makes the missing step and says so; do not make it again. With several schedulers on one optimizer, give them in `state=` in the order in which your loop steps them: the missing steps are made in that order. If it did not (once per epoch, `ReduceLROnPlateau`), and for a gradient scaler or another object in `state=`, `load_snapshot` warns that you may have to. It also only warns when the run had one or two steps, too few to know what your loop does, and when an error came after another forward pass (a prediction before `scheduler.step()`), because that looks like the next iteration. After three steps or more, such a late error is not noticed if the scheduler does not step after every optimizer step. A `break` just before `scheduler.step()` is a normal end: it is told only if the scheduler had stepped after every optimizer step before, and at least twice. Not noticed: a Ctrl-C that lands inside `scheduler.step()`, after it has counted the step and before it has set the learning rate. Runs recorded by older versions have neither: if such a run ended early, and your loop calls `scheduler.step()` after every optimizer step, call it once after loading its last snapshot.
- **Settings changed by hand** after `optimizer.step()`, such as the weight decay, are only in the snapshot when `state=` is used (or with several optimizers).
- **Gradients that are never cleared** are not saved with one optimizer, so resuming such a training is not exact. With several optimizers they are saved.
- **Several optimizers:** pass all of them to `inspect` and to `load_snapshot`. A snapshot is taken when the whole iteration is over, and resuming from it is exact if every iteration has the same steps, or if the optimizers share a backward pass. If an optimizer with a backward pass of its own steps only now and then (a GAN whose generator trains every fifth step), nothing in the recording tells whether its step ended one iteration or began the next. The snapshot counts it with the step before, which is right if your loop steps it after the first optimizer, and `load_snapshot` warns. An iteration in which it did not step is not in doubt, unless it had a backward pass all the same (a generator that adds up its gradients over four iterations): nothing tells whether that pass ended the iteration or began the next, so `load_snapshot` warns that the gradients, the random state and the buffers may not be those of the end. Several backward passes and then all the steps are exact, without a warning. Gradients left over from one iteration to the next are saved, also when the process is killed right after it. `load_snapshot` also warns about snapshots of older versions, which held half an iteration.
- **What goes unnoticed with several optimizers:** the recording compares each iteration with the first one, so a loop whose first iteration differs can mislead it. (1) An optimizer comes first in the loop, but is left out in the very first iteration only, and the process is killed before the run ends. (2) The number of backward passes varies, or gradients are cleared in some iterations only, or the first iterations make no step at all, and a snapshot is loaded from a run that was killed before a later iteration showed it. (3) After all optimizers have stepped together, another backward pass follows, and the first step came after at least as many passes as there are between two later ones: this looks like plain accumulation.
- **RNG:** snapshots restore torch (CPU and CUDA), Python `random` and NumPy.
- **Frozen parameters are saved once.** Parameters with `requires_grad=False` (the base model under LoRA or another adapter) go to `snapshots/frozen-base.pt` at the first snapshot, with a SHA-256 per tensor; later snapshots hold the trainable parameters and optimizer state and refer to the base by digest. A frozen tensor edited in place is detected (by its version counter, then its digest) and stored in full in later snapshots. Loading checks every digest and raises `SnapshotIntegrityError` on a mismatch or a missing base file. For SmolLM2-135M with a rank-8 LoRA, a snapshot went from 518.7 MB to 5.5 MB, plus the 513 MB base once ([measurement](https://github.com/Marioiubas/NeuralSurgeon/blob/main/benchmarks/open_models/neurosurgery/2026-12-14-snapshot-size/measure.json)). `snapshot_frozen="every"` keeps the previous behaviour.
- **Safe loading:** snapshots and black boxes load with `weights_only=True`. The black box stores non-tensor inputs as their `repr`, so it loads safely too. A file that needs full unpickling raises `UntrustedFileError` unless you pass `trust=True`.
- **Black box references:** the black box keeps references to the inputs, not copies. An input changed in place after the forward pass is flagged `modified_after_capture` in the dump.

### Which snapshot to go back to

If a run went wrong and you don't know when, compare its snapshots on the same held-out examples and go back to the one with the lowest loss:

```python
def held_out_loss(step):
    model.load_state_dict(run.snapshot_model_state(step))
    model.eval()
    with torch.no_grad():
        loss = sum(float(loss_fn(model(x), y)) for x, y in held_out) / len(held_out)
    return loss if math.isfinite(loss) else math.inf


best = min(reversed(run.snapshots()), key=held_out_loss)  # the newest one if several are equal
model.train()
run.load_snapshot(best, model=model, optimizers=opt)
```

- **Keep enough snapshots.** Only the last 3 are kept by default; set `keep_snapshots` higher, or the good one may be gone.
- **It overwrites `model`.** Run it after training has ended, or with a fresh model and optimizer.
- **It sees only what the loss shows.** Damage in the optimizer's memory may not have reached the loss yet. And a healthy run can look slightly better a snapshot earlier: in the study below that happened in 11 of 100 healthy runs, by one or two snapshots.
- **How well it is tested:** on small networks with invented faults only. There it lost 204 training steps on average, going back to before the first finding of `ns.analyze` 361, and carrying on from the newest snapshot 587; a perfect choice would have lost 143 ([study](https://github.com/Marioiubas/NeuralSurgeon/blob/main/experiments/checkpoint_check/CKP2_RESULTS.md)). Large models and real faults are untested.

## Time travel: replay, bisect, what-if

With snapshots, NeuralSurgeon can rewind training. You give it one training step and a way to get the batch for step *k*. [`examples/replay.py`](https://github.com/Marioiubas/NeuralSurgeon/blob/main/examples/replay.py) runs all of this end to end.

The contract:

- **Snapshots are opt-in:** record with `inspect(..., snapshot_every=N)`. A snapshot at step *k* holds the state after step *k*.
- **Steps are 0-based:** the first `optimizer.step()` is step 0, and `batch_at(k)` returns the batch step *k* used.
- **`train_step` does what the loop did.** `bisect()` first replays one step and raises `ReplayMismatchError` if its loss differs from the recording, so wrong data fails loudly instead of giving a wrong answer.
- **Runs recorded through the Lightning or Hugging Face integrations cannot be replayed:** the Trainer owns the loop, so there is no `train_step` to call.

```python
def train_step(model, opt, batch):
    x, y = batch
    loss = F.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss


def batch_at(k):  # the batch step k used (an unshuffled loader here)
    return dataset[k * bs : (k + 1) * bs]


rp = ns.Replay("runs/my-run", model, opt, train_step, batch_at)
bad = rp.bisect()  # binary search over snapshots, then step by step
# BisectResult(step=15, last_good_snapshot=12, ...)
fix = rp.run(bad.last_good_snapshot + 1, bad.step + 50, changes={"lr": 0.1})
clip = rp.run(bad.last_good_snapshot + 1, bad.step + 50, changes={"clip_grad_norm": 1.0})
print(ns.timetravel.compare(fix, clip))
```

- **Bisect** reports more than a step: `reproduced` (the replay hit the recorded failure), `monotone` (no snapshot after the first bad one looked healthy again), the `interval` it narrowed down, and notes. If the failure doesn't reproduce, it says so; it doesn't guess.
- **Verify** checks a replay against the recording: `rp.verify(100, 200)` returns `exact`, `within_tolerance` (with `rtol`/`atol`), `diverged` (with the first mismatching step), or `no_reference` (nothing was compared: no recorded loss for these steps, or `train_step` returns none).

`changes` takes `lr`, `lr_scale`, `clip_grad_norm`, `freeze` (parameter-name prefixes), `weight_decay`, or `fn(model, optimizers)` returning an undo function. Each replay is recorded at full detail (histograms every step, exact NaN counts) as a child run under `runs/my-run/replays/`, so it shows up in the UI next to the original. Replay without changes reproduces the original losses bit-for-bit on CPU; on GPU this needs deterministic kernels.

### Experiments: which fix, and by how much

*Experimental: works and is tested, but the interface may change.*

`ns.experiment` runs several arms from one snapshot over the same batches, next to an unchanged control, and compares them seed by seed:

```python
res = ns.experiment(rp, {"lr/10": {"lr_scale": 0.1}, "clip 1": {"clip_grad_norm": 1.0}}, start=1, horizon=30)
print(res)
```

```
steps 1..30, 1 seed(s), compared on tail loss (lower is better)
  arm                   tail loss   ± spread     vs control  better in  diverged
  control                     nan          0                               1/1
  lr/10                   0.85007          0  ctrl diverged        1/1     0/1
  clip 1                   346.35          0  ctrl diverged        1/1     0/1
  note: one seed: no estimate of noise; differences may not hold under other randomness
  note: compared on training loss of the replayed batches; pass eval_fn for held-out data
  note: short horizon (30 steps) favours arms that lower the loss quickly
  note: control diverged in 1/1 seed(s) (at step 15)
```

- `seeds=[0, 1, 2]` reseeds the RNGs at `start`, the same way for every arm. Arms of one seed share their randomness, and the spread across seeds shows how much of a difference is noise. If training has no randomness, the result says the seeds added nothing.
- `eval_fn=lambda m: val_loss(m)` compares on held-out data instead of training loss.
- `record=True` keeps every arm as a replay run for the UI.

The result notes its own limits: short horizons favour arms that lower the loss fast, training loss isn't generalization, and a few seeds are a few samples. It answers "what happens from this snapshot on", not "what is the best LR for the whole run".

## Live surgery

*Experimental: works and is tested, but the interface may change.*

A run being recorded can be changed while it trains, without a restart: from the UI, from another terminal, or from code.

![Reviving dead units from a finding](https://raw.githubusercontent.com/Marioiubas/NeuralSurgeon/main/docs/surgery.png)

The run above has every unit of layer `3` dead, so the loss is stuck at ln(4). While it runs, the finding offers **Revive dead units**. One click re-initializes them (ReDo: fresh incoming weights, zero outgoing weights, so the output doesn't jump) and the loss starts falling.

```bash
neuralsurgeon surgery runs/my-run lr_scale value=0.1 params=encoder.layer.11   # per-layer LR
neuralsurgeon surgery runs/my-run freeze params=embeddings
neuralsurgeon surgery runs/my-run clip max_norm=1.0
neuralsurgeon surgery runs/my-run reinit_dead module=mlp.act
neuralsurgeon surgery runs/my-run fp32 module=attn.softmax                      # under autocast
neuralsurgeon surgery runs/my-run capture steps=50                              # full detail for 50 steps
neuralsurgeon surgery runs/my-run undo id=s2
neuralsurgeon surgery runs/my-run pause                                         # hold at the step boundary; then resume
neuralsurgeon surgery runs/my-run stop                                          # snapshot, then exit cleanly
```

```python
ns.surgery.send("runs/my-run", {"op": "lr", "value": 1e-4})  # from any process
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
| `pause`, `resume` | hold training at the step boundary (commands still apply, the heartbeat goes on); continue |
| `undo` | revert an earlier intervention by id |

How it works: the run reads JSON commands from `<run>/control/inbox/` at step boundaries (a directory poll every 0.25 s; the cost is below measurement noise). Every command is applied between two steps and logged as a `surgery` event on the run's timeline, with the wall-clock times it was sent (`requested_at`) and applied (`applied_at`). Replay applies logged interventions again at the same steps, so a run with surgery still replays bit-for-bit, which the tests check. While a run is live, the UI refreshes every 2 s and re-runs the detectors as data arrives, and findings that surgery can address get a button.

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

## Fine-tuning (preview): LoRA, adapters, base models and dataset versions

The first pieces of the fine-tuning track ([plan](https://github.com/Marioiubas/NeuralSurgeon/blob/main/docs/PERSONALIZATION.md)). Tested on CPU and on an Apple M4 (MPS) with GPT-2, distilgpt2 and Qwen2.5-0.5B, where recording a LoRA run with the `light` profile usually cost about 1% over a plain loop (−0.6% to +5.5% over eleven runs) ([numbers](https://github.com/Marioiubas/NeuralSurgeon/blob/main/docs/BENCHMARKS.md)). NVIDIA GPUs are not tested yet.

```python
import neuralsurgeon as ns

data = ns.tune.dataset("support_tickets.jsonl")  # also .json, .csv, .tsv, a list of dicts, a HF dataset
print(data.id, data.rows, data.schema)  # ds_<16 hex digits>, row count, field types
data.verify()  # False once the file changes

base = ns.tune.load_base("Qwen/Qwen2.5-0.5B")  # hub name (pinned to the resolved commit) or a local directory
print(base.id, base.info.n_params, base.info.revision)

res = ns.tune.lora(base, data, lr=2e-4, epochs=2, name="support-bot")  # recorded and diagnosed
print(res.ok, res.eval_loss, res.adapter_id, res.version)  # findings are in res.findings

model, base, rec = ns.tune.adapters.load("support-bot")  # latest version; or "support-bot@1", or an ad_ ID
ns.tune.adapters.export("support-bot", "export/", merged=True)  # a plain HF model in safetensors
more = ns.tune.lora(ns.tune.load_base("Qwen/Qwen2.5-0.5B"), new_data, resume_from="support-bot", name="support-bot")
print(ns.tune.format_lineage(ns.tune.lineage(more.adapter_id)))
```

```bash
neuralsurgeon tune dataset support_tickets.jsonl
neuralsurgeon tune base ./my-model --task seq-cls
neuralsurgeon tune list datasets
neuralsurgeon tune adapters --name support-bot
neuralsurgeon tune lineage support-bot
neuralsurgeon tune export support-bot@2 export/ --merged
```

`tune lineage` prints where an adapter came from:

```
ad_<16 hex>  support-bot v2  ok  eval loss …
├─ base    bm_<16 hex>  Qwen/Qwen2.5-0.5B @ <commit>  (Qwen2ForCausalLM, … params)
├─ data    ds_<16 hex>  … rows  new_tickets.jsonl
├─ run     runs/lora-…
└─ parent  ad_<16 hex>  support-bot v1  ok  eval loss …
```

- **Same data, same ID.** A dataset version's ID is a hash of its rows in order, wherever they came from. One edited, added, removed or reordered row gives a new ID. Values are hashed as JSON, so a CSV's `"1"` and a JSONL's `1` differ. `iter_rows()` re-hashes while reading and raises `DatasetChangedError` at the end if the source changed.
- **Pinned base models.** A hub model's ID comes from its name and resolved commit; a local model's from the bytes of its top-level model files (cached by size and mtime). Dtype and task do not change it. A missing padding token is set to the end-of-sequence token, and the record says so.
- **LoRA with the debugger attached.** `ns.tune.lora` runs a plain PyTorch loop over a peft LoRA adapter, recorded with the `light` profile. It holds out a share of the rows and logs `eval/loss`, so `overfitting` can tell you to stop earlier. Rows can be `prompt`/`completion` (the loss is on the completion only), chat `messages` (on the last assistant reply) or `text`; classification bases use `text` + `label`. The adapter lands in `<run>/adapter` with a `neuralsurgeon.json` naming the base, the dataset version, the settings and the findings. `res.ok` is False when an error-level finding was reported.
- **Adapter registry.** Every adapter `lora` trains is registered (pass `register=False` to skip): its ID hashes its weights and its base, its files are copied into the registry so deleting the run does not lose it, and `name=` numbers versions (`support-bot` v1, v2, …). `adapters.load` refuses a base whose ID differs from the one the adapter was trained on. `load` and `export` refuse adapters whose run had an error-level finding unless `force=True`. `resume_from=` continues training a registered adapter and records it as the new adapter's parent.
- **No out-of-memory crashes.** Before loading, `load_base` checks the weights fit in available RAM (and GPU memory on CUDA). Before the first step, `lora` estimates what a step needs (adapter, Adam state, activations for the longest batch, logits, attention scores where kept) and refuses a job over 80% of what the device has free, with a breakdown and what to lower. While training on CPU or Apple Silicon a watchdog stops the run cleanly if available RAM drops below 1 GiB or 5% of RAM; a GPU out-of-memory error also stops it cleanly. A stopped run keeps its adapter, with `stopped_reason` set and `ok` False. The estimate was within 0.98–1.10x of measured peak memory on eight CPU configurations. On Apple Silicon (M4) it adds a term for the Metal allocator cache; weights plus estimate was 1.09–1.95x the driver's peak over six LoRA runs. It has not been checked on an NVIDIA GPU yet. `memory_check="warn"|"off"`, `memory_fraction=` and `memory_floor=` adjust it.
- **Lineage.** `ns.tune.lineage(ref)` links an adapter to its base, training and eval dataset versions, run, parent chain and children; exports carry it in `neuralsurgeon.json`.
- **Records** go to a local registry, `$NEURALSURGEON_HOME/registry` (default `~/.neuralsurgeon`). Pass `register=False` or `--no-register` to skip it.
- Dataset versioning needs only the core install; hub datasets, model import and LoRA need `pip install "neuralsurgeon[finetune]"`.

## Python API

The full reference, generated from the docstrings, is in [docs/API.md](https://github.com/Marioiubas/NeuralSurgeon/blob/main/docs/API.md).

```python
import neuralsurgeon as ns

with ns.inspect(
    model,
    opt,
    run="gpt-small",
    runs_dir="runs",
    profile="standard",  # light | standard | full: defaults for the arguments below
    stats_every=1,  # record tensor stats every N steps
    hist_every=50,  # log-scale histograms every N steps
    weight_every=10,  # weights + Adam state every N steps
    update_every=10,  # update/weight ratio every N steps
    capture=("act", "act_grad", "grad", "weight", "update", "opt"),
    halt_on_nonfinite=False,
    blackbox_steps=4,  # inputs kept for the black box
    snapshot_every=None,
) as session:
    for x, y in loader:
        out = model(x)
        loss = criterion(out, y)  # the loss is captured from the tensor you call backward() on
        ns.log(acc=(out.argmax(1) == y).float().mean())  # any other scalars (ns.log(loss=...) takes precedence)
        loss.backward()
        opt.step()
        opt.zero_grad()

run = ns.open("runs/gpt-small")
run.findings()
run.series("blocks.3.mlp.fc2.weight", "rms", kind="grad")  # kind: act, act_grad, grad, weight, update, opt
tensors, steps, matrix = run.matrix("grad", "rms")  # layer x step
run.scalar("loss")
run.hist("blocks.3.mlp", step=500)
```

- **Profiles** set defaults; any argument you pass explicitly wins.

  | profile | tensor stats | activation grads | histograms | weights / updates / Adam | non-finite counts |
  |---|---|---|---|---|---|
  | `light` | every 10 steps | no | every 500 steps | every 100 steps | presence only |
  | `standard` (default) | every step | yes | every 50 steps | every 10 steps | presence only |
  | `full` | every step | yes | every step | every step | exact counts |

  Loss, learning rate and logged scalars are recorded every step in all profiles. Use `light` to leave monitoring on for long runs; use `standard` or `full` when debugging. [docs/PROFILES.md](https://github.com/Marioiubas/NeuralSurgeon/blob/main/docs/PROFILES.md) shows which detectors work under each profile, measured on the zoo (under `light`, a run that explodes within a few dozen steps is reported as a NaN, without the gradient explosion behind it).
- Steps are detected from `optimizer.step()`. Without an `optimizer` argument, any optimizer that owns the model's parameters is picked up.
- For inference, call `ns.step()` yourself.
- Gradient accumulation is handled: the micro-batches of one step are combined exactly.
- **Labels:** when the model's forward gets `labels=` (the Hugging Face convention, with `input_ids=`), the session records, on recording steps, the share of labels equal to -100, the most common label and its share, and how often labels equal the inputs. Loops that pass targets to the loss instead can call `ns.log_labels(y)` (or `ns.log_labels(labels, input_ids=ids, ignore_index=pad)`). These feed `ignored_labels`, `padding_in_loss` and `unshifted_labels`; no host synchronization is added.
- **Mixed precision:** pass the GradScaler, `inspect(..., state={"scaler": scaler})`, or `session.add_state(scaler=scaler)` when it is created later. The session then records the loss itself rather than `loss x scale`, records the scale and each skipped step as its own step, does not report the inf/NaN gradients a skipped step is expected to have, and does not flag scaled gradients near the float16 limit (that is the scaler's job; `amp_scale` reports when it fails). Without it, a skipped step merges into the next one and the recorded loss is the scaled one.
- **Memory for update statistics:** on a step that records updates (every 10th step in `standard`), the session copies every parameter before `optimizer.step()` and frees the copy right after, so that step's peak memory grows by the size of the parameters (the same device and dtype; `benchmarks/overhead.py` reports it). If that does not fit, leave `"update"` out of `capture=`; the `update_ratio` detector then has nothing to read, and everything else is unaffected.

## How it works

- **Capture:** forward hooks on leaf modules (activations), the model's input and output, tensor hooks on outputs (activation gradients), and optimizer pre/post hooks (parameter gradients, weights, updates, Adam state). `optimizer.step(closure)` is supported: gradients are read after the closure runs.
  - Each tensor is reduced on its own device to one small vector (sum, sum of squares, min/max, nonzero count, plus extras such as dead units).
  - All vectors are stacked and copied to the host **once per step**. Derived stats are computed on the host.
- **Store:** one directory per run: Parquet stats (long format: step, tensor, stats), histograms, scalars, `events.jsonl` and `findings.json`. A background thread writes the files. See `neuralsurgeon/store.py` for the layout.
- **UI:** React with Canvas `ImageData` heatmaps (one pixel per cell, so thousands of layers × steps stay fast), served by a small standard-library HTTP server.

### Overhead

`python benchmarks/overhead.py`: interleaved randomized trials, medians, and paired-ratio 90% intervals. Shared 4-vCPU VM, **CPU only**, commit `c5003a8` (raw JSON in `benchmarks/results/`):

| profile | MLP, 2.1M params | Transformer, 3.2M params | disk/step |
|---|---|---|---|
| `light` | +6% [0, +16] | +6% [+3, +14] | 0.3–0.4 KB |
| `standard` (default) | +74% [+61, +104] | +40% [+34, +50] | 2.4–3.0 KB |
| `full` | +483% [+470, +563] | +331% [+324, +353] | 7.4–10.2 KB |

- **`light`** is for leaving monitoring on. On these CPU runs it costs a few percent, all of it on the recording step (every 10th: +38% on the MLP, +23% on the transformer); the steps in between cost nothing measurable. It is not shown to meet the 3% target: an earlier run (`341fc0c`) measured +0.5% and −1.7%, and runs on this shared VM vary by several percent.
- **`standard` and `full`** are debugging modes.
- **On CPU**, the reductions compete with training for the same cores, so this is a worst case.
- **GPU** numbers aren't measured yet; run the benchmark with `--device cuda`.

Method, full results and caveats: [docs/BENCHMARKS.md](https://github.com/Marioiubas/NeuralSurgeon/blob/main/docs/BENCHMARKS.md).

## Development

```bash
pip install -e ".[dev]" && pytest -q
```

Lint, type checks, coverage, the UI build and what a change needs: [CONTRIBUTING.md](https://github.com/Marioiubas/NeuralSurgeon/blob/main/CONTRIBUTING.md).

## Known limitations

- PyTorch only. FSDP and DeepSpeed aren't supported yet. DDP is supported (tested with two CPU processes on gloo, not on multi-GPU or multi-node).
- Activation memory is measured on torch versions that can report whether you have saved-tensor hooks of your own (not torch 2.1); elsewhere the memory report has params, grads and optimizer state only.
- Nested and concurrent sessions work: each thread records into its innermost open session, with its own settings.
- The loss is copied to the host every step, in every profile.
- While a session is active, `torch.Tensor.backward` is wrapped to capture the loss. It is restored on exit.
- With several optimizers (for example GANs), steps are counted on the first optimizer that steps: a step is everything from its `step()` up to its next one. Snapshots of such runs are described under [Black box and snapshots](#black-box-and-snapshots). The gradient and weight statistics of the other optimizers are recorded one step later, so the last ones form a step of their own.
- `frac_nonfinite` is 1.0 when a tensor contains any NaN/Inf. Pass `exact_nonfinite=True` for exact fractions (costs one extra pass per tensor).
- Surgery is applied at step boundaries, so a command waits for the current step to finish. With closure-based optimizers (LBFGS), `clip` and `lr_scale` aren't supported. `lr` is overwritten by an LR scheduler on its next step; use `lr_scale` with schedulers.
- Replay needs `batch_at(step)` to return the same batch the original run used; data loaders with shuffling must be seeded per epoch.
- Analysis runs when the run closes and on `neuralsurgeon analyze` (which saves its findings only if the run is over), not continuously during training (except the immediate NaN alert).
