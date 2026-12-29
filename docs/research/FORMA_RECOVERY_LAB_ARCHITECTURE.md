# Forma Recovery Lab — architecture

Status: **proposed**. This document describes a design built on parts that are
**implemented**. Two studies on one small network have run since (Campaign IV, WS4 and WS4b); going
back to a checkpoint was the most reliable response. What comes next is in
[`NEURAL_RECOVERY_PROGRAM.md`](NEURAL_RECOVERY_PROGRAM.md).

## Question

When a training run fails, which response gets back to a healthy trajectory with the least
compute and the least lasting damage? The candidates are:

- a targeted, reversible intervention (live surgery);
- a conventional response: restart from a checkpoint, lower the learning rate, skip the
  batch.

## Building blocks that already exist

| Block | Module | Status |
|---|---|---|
| Recording: per-step loss, gradients, weights, activations, events, opt-in snapshots with RNG | `neuralsurgeon.recorder`, `store` | implemented |
| Diagnosis: about 30 detectors (non-finite, exploding/vanishing, dead units, saturation, LR jump, update ratio, AMP scale, label/padding bugs, rank desync, memory pressure, …) | `neuralsurgeon.analysis` | implemented |
| Bisection to the first bad step; exact replay from snapshots; counterfactual re-runs (`changes={"lr": …}`) | `neuralsurgeon.timetravel.Replay` | implemented (own training loops only, not HF/Lightning Trainer) |
| Live surgery (`lr`, `lr_scale`, `clip`, `freeze`, `reinit_dead`, `undo`, …), logged and replayable | `neuralsurgeon.surgery` | implemented, experimental |
| Run comparison | `neuralsurgeon.diff` | implemented |
| Distributed execution with canonical workload identity | `neuralsurgeon.personalize.computemesh` | adapter implemented; not run on a live coordinator |
| Signed scoring and gating | CodeProof via `personalize.codeproof` / `promotion` | implemented |

## Proposed pipeline

```
 anomaly recipe ──► clean run + faulted run (same seed, snapshots on)
                        │
                        ▼
               analysis.analyze()  ──► findings (detector, step, severity)
                        │
                        ▼
               Replay.bisect()     ──► first bad step s*
                        │
       ┌────────────────┼──────────────────────────┐
       ▼                ▼                          ▼
 conventional arms   surgery arms             no-op arm
 (restart@ckpt,      (lr_scale, clip,         (let it run)
  LR×0.1, skip)       reinit_dead, freeze)
       │                │                          │
       └──── each arm = one ComputeMesh job (workload/v1 id), ≥3 seeds ────┘
                        │
                        ▼
      outcome metrics ─► CodeProof report ─► signed gate decision (research policy)
```

### Anomaly recipes (controlled, synthetic)

- Learning-rate spike at step t.
- A corrupted data shard (label noise or NaN inputs).
- Loss scaling overflow.
- A dead layer (zeroed or saturated).
- Optimizer epsilon misconfiguration.

Each recipe is a versioned file with a digest. The faulted run differs from the clean run
only by the recipe.

### Outcome metrics

Every metric is `null` plus a status on failure.

| Metric | Meaning |
|---|---|
| `recovered` | Validation loss within ε of the clean run at step T, where ε and T are fixed per recipe before running. |
| `extra_compute` | Steps or CPU-seconds beyond the clean run. |
| `lasting_damage` | Final validation metric minus the clean run's; forgetting on a held set. |
| `exact_reversibility` | For interventions claimed reversible: `undo`, then replay, matches the no-intervention trajectory bit for bit. |
| `detector_latency` | Steps from fault to first finding. |

### Comparison rule

- An intervention arm is called better only if it is paired against the best conventional
  arm on the same seeds, with a significant difference (Holm-corrected) and the same sign
  on every seed.
- Otherwise the report says so.
- A detector that fires is correlation. Only an arm comparison supports a causal claim
  about recovery.

## Boundaries

- **Scope.** Research tool. Nothing here changes a production training run automatically.
  Surgery on a live run needs an explicit command from its operator.
- **Checkpoints.** Original checkpoints and snapshots are never overwritten. Counterfactual
  runs write to new run directories.
- **Memory guards.** These stay on (`neuralsurgeon.tune.memcheck` and ComputeMesh resource
  limits).
- **Chronos and Constellation** (system-level simulation, hardware placement) are not
  integrated. NeuralSurgeon keeps tensor-level replay; any connection is proposed in
  `NOETFORM_INTERFACE_NOTES.md`.
