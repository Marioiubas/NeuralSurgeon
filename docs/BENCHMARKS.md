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

Commit `c5003a8` (clean tree), 15 interleaved trials × 50 steps per model, nothing else running on the VM. Raw output with provenance: [`benchmarks/results/2026-12-08-cpu-mlp.json`](../benchmarks/results/2026-12-08-cpu-mlp.json) and [`…-transformer.json`](../benchmarks/results/2026-12-08-cpu-transformer.json).

**MLP:** 2.1M parameters (8 × [Linear 512, GELU, LayerNorm]), batch 256, AdamW.

| profile | ms/step (median) | IQR | overhead (90% CI) | disk/step |
|---|---|---|---|---|
| off | 19.9 | 18.2–22.3 | — | — |
| off + `loss.item()` | 21.1 | 17.4–22.9 | −3.3% [−6.4, −0.3] | — |
| `light` | 21.7 | 20.2–25.0 | +6.2% [+0.4, +16.2] | 0.3 KB |
| `standard` | 37.1 | 32.0–39.8 | +74.4% [+60.6, +103.7] | 2.4 KB |
| `full` | 122.8 | 116.4–131.1 | +483% [+470, +563] | 7.4 KB |

Snapshot (model + optimizer + RNG): 30 ms.

**Transformer:** 3.2M parameters (4 encoder layers, d=256, 4 heads, sequence 32), batch 32, AdamW.

| profile | ms/step (median) | IQR | overhead (90% CI) | disk/step |
|---|---|---|---|---|
| off | 79.7 | 78.7–85.5 | — | — |
| off + `loss.item()` | 83.8 | 77.8–88.3 | +2.4% [−0.4, +6.3] | — |
| `light` | 88.1 | 82.3–95.2 | +6.1% [+3.1, +13.9] | 0.4 KB |
| `standard` | 111.8 | 109.2–121.3 | +40.0% [+33.9, +50.0] | 3.0 KB |
| `full` | 352.6 | 342.0–360.6 | +331% [+324, +353] | 10.2 KB |

Snapshot: 55 ms.

**Where `light`'s cost goes.** Each step timed on its own, with a sync before and after (120 steps; 12 of them record):

| | baseline step | `light` off step | `light` recording step |
|---|---|---|---|
| MLP | 20.5 ms | 19.2 ms | 28.2 ms (+38%) |
| Transformer | 83.0 ms | 84.9 ms | 102.2 ms (+23%) |

Off steps cost the same as an uninstrumented step; the overhead is the recording step, every 10th, which averages out to a few percent.

**The loss sync.** The recorder copies the loss to the host every step. Doing only that (`off + loss.item()`) is within noise of `off` on both models on CPU. On a GPU it is a synchronization per step; most training loops already make one to log the loss.

**Memory for update statistics.** On a step that records updates, the session holds one copy of every parameter from the start of `optimizer.step()` to its end: 8.1 MiB for the MLP and 12.4 MiB for the transformer, exactly the parameter size, in every profile (only how often it happens differs: every 100th step under `light`, 10th under `standard`, every step under `full`). On a GPU this raises that step's peak by the size of the parameters; leave `"update"` out of `capture=` to avoid it. The CUDA peak per step is reported by `overhead.py` on a GPU and has not been measured.

**Earlier runs, same VM:**

| run | MLP `light` | MLP `standard` | Transformer `light` | Transformer `standard` |
|---|---|---|---|---|
| before zero-count skipping | +10% [−2, +17] | +103% [+96, +120] | +3.7% [+1.3, +6.9] | +42% [+27, +48] |
| after zero-count skipping (f5756cd) | +12% [+2, +25] | +75% [+54, +81] | +0.4% [−4.4, +10.1] | +37% [+32, +41] |
| `341fc0c` (other agents running on the VM) | +0.5% [−4.1, +5.1] | +78.5% [+62, +87] | −1.7% [−11.0, +8.2] | +39% [+32, +42] |
| `c5003a8` (above) | +6.2% [+0.4, +16.2] | +74.4% [+61, +104] | +6.1% [+3.1, +13.9] | +40% [+34, +50] |

The intervals of successive runs overlap, so no change between them is claimed. What the data supports: `light` costs a few percent on both CPU models (0–16% at the extremes of the intervals), all of it on recording steps; `standard` costs about 75% on the MLP and 40% on the transformer.

### Apple Silicon: M4, 16 GB unified memory (MPS), macOS 26.5, torch 2.15.0, Python 3.12

Measured 2026-12-13 on the owner's MacBook Air at commit `d282a05`, with other applications open (memory was partly compressed). Raw summaries: [`benchmarks/results/2026-12-13-mps-overhead.json`](../benchmarks/results/2026-12-13-mps-overhead.json).

| model | step (off) | `light` | `standard` | `full` | `off+item` |
|---|---|---|---|---|---|
| MLP, 2.1M params, 15×50 steps | 3.66 ms | +12.8% [+7.7, +21.3] | +236% [+211, +341] | +1740% | +23.2% [+20.9, +49.9] |
| transformer, 3.2M params, 11×20 steps | 16.0 ms | +4.5% [+3.8, +5.4] | +56.9% [+56.4, +57.0] | +1220% | +6.1% [+5.6, +7.6] |

On MPS each statistic is a separate kernel launch with a high fixed cost, so `standard` and `full`, which record every tensor often, cost far more than on CPU when steps are this short. `light`, the profile fine-tuning uses, costs less than the `loss.item()` sync alone on the MLP; its recording steps cost 16.3 ms against 8.8 ms for an off step (MLP) and 22.3 against 17.0 ms (transformer).

**LoRA fine-tuning on MPS.** `ns.tune.lora` (profile `light`) against a plain PyTorch loop over the same peft model, batch shapes and optimizer, median step time after 3 warm-up steps, one run each ([`benchmarks/lora_mps.py`](../benchmarks/lora_mps.py), [`results`](../benchmarks/results/2026-12-13-mps-lora.json)):

| model | dtype | batch × tokens | plain | recorded | difference |
|---|---|---|---|---|---|
| distilgpt2 | float32 | 4 × 88 | 86.8 ms | 89.0 ms | +2.5% |
| GPT-2 | float32 | 4 × 88 | 133.4 ms | 134.5 ms | +0.8% |
| GPT-2 | float32 | 4 × 168 | 256.2 ms | 256.0 ms | −0.1% |
| GPT-2 | float32 | 8 × 128 | 366.8 ms | 364.7 ms | −0.6% |
| GPT-2 | bfloat16 | 4 × 88 | 120.1 ms | 121.6 ms | +1.3% |
| Qwen2.5-0.5B | bfloat16 | 2 × 168 | 422.0 ms | 421.5 ms | −0.1% |

Run-to-run noise is a few percent: Qwen2.5-0.5B repeated four more times at commit `052c6f5` gave +5.5% (a 20-step run), +1.2%, +0.6% and +1.0%. What the data supports is that recording a LoRA run with `light` costs a few percent at most on these models, usually about 1%; ten of eleven runs were under the 3% target. No detector reported a warning or error on these runs.

**Memory estimate on MPS.** The same runs compared `memcheck.estimate_training` with measured memory (sampled after each forward and each module's backward). Before the change in this release, the estimate was 1.19–1.84× the peak of live tensors, but 0.57–0.88× of weights plus estimate against the Metal driver's peak, which includes its allocator cache and is what takes RAM. An allocator-cache term (the larger of 1.25 GiB and half of weights plus estimate) is now added on MPS; with it, weights plus estimate is 1.09–1.95× the driver's peak on all six runs. The pre-flight check refused GPT-2 at batch 8 × 163 tokens on this machine at the time (3.0 GiB needed, 2.1 GiB budget out of 2.6 GiB free), as intended.

### NVIDIA GPU

Not measured yet. [GPU_BENCHMARK.md](GPU_BENCHMARK.md) has step-by-step instructions for anyone with an NVIDIA GPU; `python benchmarks/gpu_suite.py` checks the setup and writes one JSON file per model to `benchmarks/results/`.

## Reading the numbers

- **`light` on CPU:** within a few percent of zero on both models (intervals above), not demonstrably under the 3% target on this VM.
- **Off-steps cost almost nothing.** Timing `light` steps one by one shows those that record nothing within noise of uninstrumented steps. All the cost sits on the one recording step in ten.
- **Recording steps.** On the MLP a recording step costs about +40% (about 7.5 ms on an 18 ms step), amortized over 10 steps. Raise `stats_every` to trade resolution for less overhead.
- **`standard` is a debugging mode.** It reduces every activation, activation gradient, gradient and parameter on every step. On small CPU models each reduction is dominated by per-op overhead, hence +40–80%.
- **GPU is untested.** The reductions are small kernels next to large matmuls, so the relative cost may be lower; but the loss is copied to the host every step, which forces a synchronization. No GPU number may be claimed until measured.
- **Snapshots** cost about one `torch.save` of the model and optimizer: 30–60 ms here for 2–3M parameters (about 25 MB with Adam state). Pick `snapshot_every` so that this is a small fraction of the time between snapshots. With frozen parameters (LoRA), only the trainable part is written after the first snapshot: 5.5 MB instead of 518.7 MB per snapshot for SmolLM2-135M with a rank-8 adapter, measured on Linux CPU (`benchmarks/open_models/neurosurgery/2026-12-14-snapshot-size/`).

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
- The loss is copied to the host every step (a GPU synchronization); measured on CPU above, not on GPU.
- Update tracking holds one copy of the parameters during an update-recording step (measured above). Keeping the copy on the CPU instead would trade that memory for a device-to-host copy of every parameter; not attempted without GPU numbers to weigh it.
