# Capture profiles and what each detector can see

`inspect(..., profile=...)` sets how much is recorded. Explicit arguments (`stats_every=`, `capture=`, ...) override the profile.

| | `light` | `standard` (default) | `full` |
|---|---|---|---|
| Statistics (activations, gradients, grad norm) | every 10th step | every step | every step |
| Activation gradients | no | yes | yes |
| Weights, updates, optimizer state | every 100th step | every 10th step | every step |
| Histograms | every 500th step | every 50th step | every step |
| Loss and logged scalars | every step | every step | every step |
| Exact NaN counts | no | no | yes |

Overhead per profile is measured in [BENCHMARKS.md](BENCHMARKS.md).

## Detector coverage

Measured with the bug zoo (`neuralsurgeon zoo --profile P`, 200 steps per case) on CPU at commits 65e2520 and e612ee2; the label, mixed-precision and overfitting detectors were measured the same way on 2026-12-08, when they were added, and `lost_records` on 2026-12-27. "Pass" means the case passed under strict scoring: the expected detector ranked first, and nothing unexplained fired. Every healthy control (13 of them) stayed clean under all three profiles.

| Detector | Reads | `light` | `standard` | `full` | Zoo case |
|---|---|---|---|---|---|
| `nonfinite` | all statistics, loss | detects; origin shown as "the loss" when the NaN appears between recording steps | pass | pass | `nan_loss` |
| `exploding_gradients` | grad norm, gradient statistics | **miss** when the run blows up within ~30 steps (2 grad-norm samples before the NaN; `nonfinite` still fires) | pass | pass | `exploding_lr` |
| `vanishing_gradients` | gradient statistics | pass | pass | pass | `vanishing_sigmoid` |
| `dead_units` | activation statistics | pass | pass | pass | `dead_relu`, `dead_conv_channels` |
| `saturation` | activation statistics | pass | pass | pass | `saturated_tanh` |
| `grads_not_cleared` | events on recording steps | pass | pass | pass | `missing_zero_grad` |
| `eval_mode_during_training` | events | pass | pass | pass | `eval_mode` |
| `params_without_grad` | events | pass | pass | pass | `detached_branch` |
| `loss_sign` | loss | pass | pass | pass | `flipped_loss_sign` |
| `loss_at_chance` | loss (50+ steps) | pass | pass | pass | `shuffled_labels` |
| `repeated_batch` | input statistics (10+ samples: 100+ steps under `light`) | pass | pass | pass | `repeated_batch` |
| `input_scale` | input statistics | pass | pass | pass | `unnormalized_inputs` |
| `adam_eps` | optimizer state (2+ samples: 200+ steps under `light`) | pass | pass | pass | `adam_eps_too_large` |
| `precision_headroom` | activation and gradient maxima (no activation gradients under `light`) | pass | pass | pass | `fp16_unscaled_inputs` |
| `lr_jump` | learning rate (every step) | pass | pass | pass | `lr_schedule_jump` |
| `amp_scale` | GradScaler scale (recording steps and skipped steps) and skipped-step flags (every step) | pass | pass | pass | `amp_huge_loss_weight` (control `healthy_amp`) |
| `overfitting` | `eval/loss` (or `val/loss`) and the training loss, at whatever steps they are logged | pass | pass | pass | `overfitting_small_dataset` (control `healthy_with_validation`) |
| `ignored_labels` | label statistics (recording steps) | pass | pass | pass | `labels_all_masked` (control `healthy_padding_masked`, 75% ignored) |
| `padding_in_loss` | label statistics | pass | pass | pass | `padding_not_masked` (control `healthy_padding_masked`) |
| `unshifted_labels` | label statistics, loss | pass | pass | pass | `labels_not_shifted` (control `healthy_hf_lm`) |
| `loss_dynamics` | loss | not measured: fires only as a side effect in the zoo | | | none |
| `update_ratio` (experimental) | updates (3+ samples: 300+ steps under `light`) | not measured | | | none |
| `activation_growth` (experimental) | activation statistics (20+ samples: 200+ steps under `light`) | not measured | | | none |
| `lost_records` | `dropped_records` in `meta.json`, events | pass | pass | pass | `disk_full` |
| `memory_pressure` | CUDA memory | not measured (no GPU) | | | none |
| `rank_desync` (experimental) | gradient and weight statistics across ranks | tested in `tests/test_distributed.py`, not per profile | | | none |

Under `light`, every detector also needs more training steps before it has enough samples. The step counts in the "Reads" column are the minimums.

## Default profile

`standard` stays the default. It is meant for debugging, and it is the only profile that passes the whole zoo at its normal overhead. `light` is for monitoring long runs. Its known blind spot is a run that blows up within a few dozen steps: `light` still reports the NaN, but not the gradient explosion that caused it or the layer where it started. If that happens, rerun those steps under `standard`, or replay them from a snapshot with `full` detail.
