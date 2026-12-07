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

### CPU: 4 vCPU shared cloud VM (Intel Xeon @ 2.30GHz), torch 2.15.0 (CPU build), Python 3.13

Commit `341fc0c`, 15 interleaved trials × 50 steps per model. Raw output with provenance: [`benchmarks/results/2026-12-07-cpu-mlp.json`](../benchmarks/results/2026-12-07-cpu-mlp.json) and [`…-transformer.json`](../benchmarks/results/2026-12-07-cpu-transformer.json). Read-only analysis agents were running on the same VM during part of these runs, so treat them as somewhat noisier than usual.

**MLP:** 2.1M parameters (8 × [Linear 512, GELU, LayerNorm]), batch 256, AdamW.

| profile | ms/step (median) | IQR | overhead (90% CI) | disk/step |
|---|---|---|---|---|
| off | 17.8 | 17.1–19.6 | — | — |
| `light` | 17.3 | 16.7–18.5 | +0.5% [−4.1, +5.1] | 0.3 KB |
| `standard` | 31.5 | 28.0–33.1 | +78.5% [+61.9, +87.3] | 2.3 KB |
| `full` | 107.8 | 106.1–118.0 | +507% [+456, +563] | 7.4 KB |

Snapshot (model + optimizer + RNG): 31 ms.

**Transformer:** 3.2M parameters (4 encoder layers, d=256, 4 heads, sequence 32), batch 32, AdamW.

| profile | ms/step (median) | IQR | overhead (90% CI) | disk/step |
|---|---|---|---|---|
| off | 89.7 | 83.3–92.3 | — | — |
| `light` | 89.3 | 82.1–93.7 | −1.7% [−11.0, +8.2] | 0.4 KB |
| `standard` | 120.5 | 112.9–129.2 | +39.4% [+32.2, +41.7] | 3.0 KB |
| `full` | 390.5 | 349.0–408.3 | +331% [+314, +353] | 10.3 KB |

Snapshot: 41 ms.

**Earlier runs, same VM:**

| run | MLP `light` | MLP `standard` | Transformer `light` | Transformer `standard` |
|---|---|---|---|---|
| before zero-count skipping | +10% [−2, +17] | +103% [+96, +120] | +3.7% [+1.3, +6.9] | +42% [+27, +48] |
| after zero-count skipping (f5756cd) | +12% [+2, +25] | +75% [+54, +81] | +0.4% [−4.4, +10.1] | +37% [+32, +41] |
| `341fc0c` (above) | +0.5% [−4.1, +5.1] | +78.5% [+62, +87] | −1.7% [−11.0, +8.2] | +39% [+32, +42] |

The `light` intervals of successive runs overlap, so no improvement between them is claimed. What the data supports: `light` is within a few percent of zero on both CPU models, but the intervals are too wide on this VM to show it is under 3%.

The conv dead-unit fix (`074c251`) came after these runs. It adds one attribute read per hooked module on recording steps and was not re-measured.

### GPU

Not measured: no GPU was available. Run `python benchmarks/overhead.py --device cuda --json out.json` and commit the output under `benchmarks/results/`.

## Reading the numbers

- **`light` on CPU:** within a few percent of zero on both models (intervals above), not demonstrably under the 3% target on this VM.
- **Off-steps cost almost nothing.** Timing `light` steps one by one shows those that record nothing within noise of uninstrumented steps. All the cost sits on the one recording step in ten.
- **Recording steps.** On the MLP a recording step costs about +40% (about 7.5 ms on an 18 ms step), amortized over 10 steps. Raise `stats_every` to trade resolution for less overhead.
- **`standard` is a debugging mode.** It reduces every activation, activation gradient, gradient and parameter on every step. On small CPU models each reduction is dominated by per-op overhead, hence +40–80%.
- **GPU is untested.** The reductions are small kernels next to large matmuls, so the relative cost may be lower; but the loss is copied to the host every step, which forces a synchronization. No GPU number may be claimed until measured.
- **Snapshots** cost about one `torch.save` of the model and optimizer: 30–60 ms here for 2–3M parameters (about 25 MB with Adam state). Pick `snapshot_every` so that this is a small fraction of the time between snapshots.

## Skipping zero counts where nothing shows them

`count_nonzero` was the most expensive reduction on CPU: about 2/3 of a 1M-element tensor's statistics, and no cheaper equivalent was faster (`bool().sum()`, `ne(0).sum()`, `sign().abs().sum()`, and an L0 norm were all measured). `frac_zero` is shown only for activations and parameter gradients, and no detector reads it, so weights, updates, Adam state and activation gradients no longer compute it (it reads NaN there).

`python benchmarks/ab_raw.py MODEL 15 STEPS`: old and new behaviour in one process, interleaved, paired. Same shared 4-vCPU VM, CPU:

| | MLP (15 × 30 steps) | Transformer (15 × 20 steps) |
|---|---|---|
| `standard`, new/old step time | 0.892 [0.866, 0.975] | 0.917 [0.860, 1.010] |
| `light`, new/old step time | 0.934 [0.863, 1.068] | 1.020 [0.923, 1.041] |

About 8–11% off a `standard` step. `light` is within noise: it records one step in ten. The overhead tables above include this change.

## Recording-step micro-optimizations (341fc0c)

Measured per call on CPU, results unchanged:
- Dead-unit fraction via `amax` over the non-channel dims instead of `(x > 0).any(dim=0)` on a transposed copy: 106 → 21 µs for a 256×512 activation, about 3.2 ms → 54 µs for a 64×64×16×16 conv map.
- Adam eps fraction counted with `count_nonzero` instead of summing float copies: about 1.6× faster per parameter.
- Counting zeros as `(x == 0).sum()` was tried and rejected: faster on ReLU outputs (many zeros), slower on gradients (few zeros).

## Known costs, not yet optimized

- Each tensor's statistics are still about 8 small kernels: sum, sum of squares, min/max, the nonzero count where shown, stacking. A fused or `_foreach` batched version may cut recording-step cost on GPUs; not attempted until GPU numbers exist.
- The loss is copied to the host every step (a GPU synchronization). Training loops usually call `loss.item()` anyway; the benchmark does not yet include that baseline.
- Update tracking clones every parameter before the step on update steps (every 100th in `light`): up to one extra copy of the parameters in memory at that moment.
