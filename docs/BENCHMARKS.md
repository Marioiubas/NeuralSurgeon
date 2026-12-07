# Overhead benchmarks

```bash
python benchmarks/overhead.py                              # MLP; picks cuda / mps / cpu
python benchmarks/overhead.py --model transformer --trials 11 --steps 20
python benchmarks/overhead.py --device cuda --json out.json
```

## Method

- **What is timed:** training steps only. Session start and close happen outside the timed region; they are per-run costs, not per-step costs.
- **Setup:** each configuration gets its own identically built model and optimizer, and its session stays open across trials.
- **Trials:** a trial runs warm-up steps, then times `--steps` steps, with one device synchronization at the end and none inside the loop.
- **Order:** trials of all configurations are interleaved in a shuffled order, so drift (thermal throttling, other load) spreads over all of them.
- **Overhead:** the median of paired ratios. Each round's time for a configuration is divided by the uninstrumented time of the same round, and the 90% interval comes from bootstrapping those ratios. On a noisy machine the interval is wide: read the interval, not the point.
- **Reported separately:** disk per step (run directory size ÷ steps) and the cost of one snapshot.

Only numbers this script printed on real hardware belong in this file.

## Results

### CPU: 4 vCPU shared cloud VM, x86_64, torch 2.15.0 (CPU build), Python 3.13

Re-measured after zero counts were dropped for weight, update, optimizer and activation-gradient tensors (see below). Both models: 15 interleaved trials × 50 steps.

**MLP:** 2.1M parameters (8 × [Linear 512, GELU, LayerNorm]), batch 256, AdamW.

| profile | ms/step (median) | IQR | overhead (90% CI) | disk/step |
|---|---|---|---|---|
| off | 20.0 | 18.8–22.6 | — | — |
| `light` | 24.6 | 19.8–26.8 | +12.1% [+1.9, +25.0] | 0.3 KB |
| `standard` | 35.0 | 31.6–39.7 | +75% [+54, +81] | 2.4 KB |
| `full` | 136.5 | 125.0–142.3 | +588% [+462, +607] | 7.4 KB |

Snapshot (model + optimizer + RNG): 38 ms.

**Transformer:** 3.2M parameters (4 encoder layers, d=256, 4 heads, sequence 32), batch 32, AdamW.

| profile | ms/step (median) | IQR | overhead (90% CI) | disk/step |
|---|---|---|---|---|
| off | 85.9 | 82.5–93.2 | — | — |
| `light` | 87.9 | 84.3–94.1 | +0.4% [−4.4, +10.1] | 0.4 KB |
| `standard` | 117.7 | 112.2–120.1 | +37% [+32, +41] | 3.0 KB |
| `full` | 369.7 | 343.5–386.9 | +319% [+304, +348] | 10.2 KB |

Snapshot: 59 ms.

Previous run, before the zero-count change: `standard` +103% (MLP) and +42% (Transformer); `light` +10% and +3.7%. The `light` intervals overlap between runs, so no change there is claimed. The MLP `light` interval is wide (+2% to +25%): the 20 ms step is short enough that VM noise dominates.

### GPU

Not measured yet: no GPU was available. Run the script with `--device cuda` and add the output here.

## Reading the numbers

- **`light` doesn't meet the under-3% target on these CPU runs.** The transformer measured +3.7% [+1.3, +6.9]. The MLP's interval, [−2.1, +16.8], is too wide on this shared VM to say more than "small".
- **Off-steps cost almost nothing.** A single-threaded per-step measurement shows `light` steps that record nothing within noise of uninstrumented steps.
- **The cost is concentrated on recording steps.** Every 10th step reduces every tensor and costs roughly +50% on the small MLP. Amortized over 10 steps, that is the overhead above. Raise `stats_every` to trade resolution for less overhead.
- **`standard` is a debugging mode.** It reduces every activation, activation gradient, gradient and parameter on every step. On small CPU models each reduction is dominated by per-op overhead, hence +40–100%.
- **GPU is untested.** On a GPU, the reductions are small kernels next to large matmuls, so the relative cost should be lower. One loss copy to the host per step remains in every profile.
- **Snapshots** cost about one `torch.save` of the model and optimizer: 30–45 ms here for 2–3M parameters (about 25 MB with Adam state). Pick `snapshot_every` so that this is a small fraction of the time between snapshots.

## Skipping zero counts where nothing shows them

`count_nonzero` was the most expensive reduction on CPU: about 2/3 of a 1M-element tensor's statistics, and no cheaper equivalent was faster (`bool().sum()`, `ne(0).sum()`, `sign().abs().sum()`, and an L0 norm were all measured). `frac_zero` is shown only for activations and parameter gradients, and no detector reads it, so weights, updates, Adam state and activation gradients no longer compute it (it reads NaN there).

`python benchmarks/ab_raw.py MODEL 15 STEPS`: old and new behaviour in one process, interleaved, paired. Same shared 4-vCPU VM, CPU:

| | MLP (15 × 30 steps) | Transformer (15 × 20 steps) |
|---|---|---|
| `standard`, new/old step time | 0.892 [0.866, 0.975] | 0.917 [0.860, 1.010] |
| `light`, new/old step time | 0.934 [0.863, 1.068] | 1.020 [0.923, 1.041] |

About 8–11% off a `standard` step. `light` is within noise: it records one step in ten. The overhead table above predates this change.

## Known costs, not yet optimized

- Each tensor's statistics are still about 8 small kernels: sum, sum of squares, min/max, the nonzero count where shown, stacking. A fused or `_foreach` batched version would cut recording-step cost on GPUs and on small CPU models.
- In `light`, the remaining cost is spread over the hooks; profiling showed no single hot spot in the recorder's own code.
- The loss is copied to the host every step, which forces a synchronization on GPU. Training loops usually call `loss.item()` anyway.
