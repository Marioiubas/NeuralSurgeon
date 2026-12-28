# CKP-1: what is frozen before the new faults exist

Part of the freeze commit of [`CKP1_REGISTRATION.md`](CKP1_REGISTRATION.md), section 5, point 3. Digests: [`frozen.sha256`](../../benchmarks/checkpoint_check/ckp1/frozen.sha256); `neuralsurgeon/` is unchanged. Python 3.13.18, torch 2.16.0+cpu. Everything is invented; it says nothing about large training runs.

```bash
sha256sum -c benchmarks/checkpoint_check/ckp1/frozen.sha256
```

## What `check` does

1. **Is there a break in this run's own course?** It walks from checkpoint to checkpoint. *Exact signs:* Adam's squares follow from the recorded gradient sizes (in healthy runs the difference is zero), its step count from the steps, the learning rate from the plan. *Limits:* how far Adam can
   move a weight in 100 steps, sudden jumps of loss, gradient and inputs, units that suddenly always say the same, less variety among the units, a loss that rises.
2. **If so, is the damage that is left worse than the steps thrown away?** It estimates the cost from Adam's memory, silent units, lost variety and the loss it is behind. If it is worse, `check` names the last checkpoint before the break, otherwise the newest.

Eleven limits and seven other fixed numbers were set on six known kinds (72 cases) and 48 healthy runs. The result hardly depends on them: changing one at a time (mostly by a third to a half) moved the average on these cases between 237 and 267 lost steps; leaving out "the loss it is behind" altogether gave 291.

`jump`: 7.5 spreads. In practice 4 spreads were equally good on faults (553 against 558 lost steps) but take half of the healthy runs for sick; that setting is reported as `jump-4`, without influence.

## The gate (twelve other known kinds, 10 cases each; 100 healthy worlds; all worlds new)

One version of `check` was measured, and it passed. A second program, written from the rules by a separate session, counted everything again: no difference.

| Asked | Result |
|---|---|
| The best rival loses at least 100 steps more than `perfect` | 338 more |
| `check` closes at least half of that | **93%** |
| Newest checkpoint named in at least 95 of 100 healthy cases | **98** |

| Average lost steps, 11 harmful kinds | |
|---|---|
| `perfect` | 393 |
| **`check`** | **416** |
| `best-loss` | 731 |
| `jump` | 842 |
| `newest` | 1,634 |

In 4 of 120 cases `check` chose a damaged checkpoint that cost 100 steps or more (`best-loss` 27, `jump` 31, `newest` 82). `garbage_momentum` did no harm on average and is not in the table.

**To be read with care:** these twelve kinds were not used to build `check`, but their author's list was known to whoever built it. The hidden kinds will be the real test.

## Known before the hidden run

- Only about one drawn world in five is fit to measure (1,080 drawn for 220 cases). Most of the others have almost finished learning at step 1,500. Worlds with a sudden drop of the learning rate are rare among the fit ones (9 of 100 healthy cases).
- V5 cannot fail: the rule for a fit world already demands it for every single world.
- After the gate, three lines were rewritten for style. Four cases run again gave the same files, byte for byte.

## What comes next, in this order

1. A separate AI session gets [`CKP1_FAULT_BRIEF.md`](CKP1_FAULT_BRIEF.md) and `ckp1_faults.py`, nothing else, and writes `ckp1_new_faults.py` (empty in this commit).
2. `python ckp1_faulttest.py OUT` tests them in six practice worlds and names the first 12 without a fault of construction.
3. They are committed together with the number of a tile of the Go checksum database that does not exist yet.
4. Case number i in the order "for number 0 to 20, for each kind in order", then `healthy-0` to `healthy-99`: seed = first 8 hexadecimal digits of SHA-256(`ckp1|<commit of the faults>|<SHA-256 of the tile>|i`), i from 1, read as a number.

```bash
OUT=benchmarks/checkpoint_check/ckp1/hidden
python experiments/checkpoint_check/ckp1.py run $OUT $OUT/seeds.json CASE     # all 352 cases
python experiments/checkpoint_check/ckp1_judge.py test $OUT
python experiments/checkpoint_check/ckp1_recount.py $OUT $OUT/test.json
```

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. The raw files are committed before they are counted.
