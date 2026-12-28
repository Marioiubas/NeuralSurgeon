# ANR-2: what is frozen before the new faults exist

Part of the freeze commit of [`ANR2_REGISTRATION.md`](ANR2_REGISTRATION.md), section 4, point 3. The digests are in [`frozen.sha256`](../../benchmarks/neural_recovery/anr2/frozen.sha256); `neuralsurgeon/` is unchanged. Python 3.13.18, torch 2.16.0+cpu. Everything is invented; it says
nothing about large training runs.

```bash
sha256sum -c benchmarks/neural_recovery/anr2/frozen.sha256
```

## What `doctor` does

It examines the network now and in the checkpoints on the 2,048 examples (loss, silent units, size of the weights, Adam's memory against the gradients of eight batches) and compares every number with healthy practice runs at the same step.

1. The newest checkpoint is healthy, and the network now is not (or something in the record jumped and the network is worse than the checkpoint) → `back-new`.
2. The network now is healthy → `nothing`.
3. The oldest checkpoint is healthy → `back-far`.
4. Nothing clean to go back to: Adam's memory is unusual → `repair`; otherwise `reinit`, which costs a healthy network nothing. It is tried for 200 steps. If the network hardly learns and is far behind, `repair` is tried, then `restart`.

`simple`: a training loss more than 5 spreads from the last hundred before the newest checkpoint → `back-new`, else `repair` (4 to 6 spreads were equally good in practice). `try`: `back-new` and `repair` for 100 steps each; the best of 130 combinations of two to five
responses and five lengths on the practice cases. Both opponents were given their best setting.

## The gate (seeds 210 to 219, healthy 210 to 309)

One version of `doctor` was measured, and it passed. All ten practice seeds for building were seen before that.

| Average lost steps, four known kinds, both forms | |
|---|---|
| `doctor` | **160** |
| `simple` | 213 |
| `try` | 396 |
| best single response (`repair`) | 489 |
| `perfect` | 143 |

- Healthy: `nothing` in 100 of 100 cases. `simple` loses 111 steps in a healthy run, `try` 199.
- 329 steps saved against the best single response (needed: 100). A second program counted all numbers again: no difference.
- **What this already shows:** against `simple` it is only 54 steps, and even `perfect` would save only 71. On the known kinds D2 could not hold. D2 needs new kinds on which there is more to win. The rule stays as registered.

## What comes next, in this order

1. A separate AI session gets [`ANR2_FAULT_BRIEF.md`](ANR2_FAULT_BRIEF.md) and `anr2_faults.py`, nothing else, and writes `anr2_new_faults.py` (empty in this commit).
2. `python anr2_strengths.py benchmarks/neural_recovery/anr2/hidden` finds the strengths and drops kinds that break a rule, W1 or W2.
3. Faults and strengths are committed together with the number of a tile of the Go checksum database that does not exist yet.
4. Seed i = first 8 hexadecimal digits of SHA-256(`anr2|<commit of the faults>|<SHA-256 of the tile>|i`), read as a number. Seeds 1 to 10 for the faults, 11 to 110 for the healthy cases.

```bash
OUT=benchmarks/neural_recovery/anr2/hidden
python experiments/neural_recovery/anr2.py run $OUT new SEED       # and known, for seeds 1 to 10; healthy for 11 to 110
python experiments/neural_recovery/anr2_judge.py test $OUT
python experiments/neural_recovery/anr2_recount.py $OUT $OUT/test.json
```

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. The raw files are committed before they are counted.
