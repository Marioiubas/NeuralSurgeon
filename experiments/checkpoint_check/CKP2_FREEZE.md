# CKP-2: what is frozen before the new faults exist

Part of the freeze commit of [`CKP2_REGISTRATION.md`](CKP2_REGISTRATION.md), section 4. Digests: [`frozen.sha256`](../../benchmarks/checkpoint_check/ckp2/frozen.sha256), all of `neuralsurgeon/` included. Python 3.13.18, torch 2.16.0+cpu. Everything is invented; it says nothing about large training runs.

```bash
sha256sum -c benchmarks/checkpoint_check/ckp2/frozen.sha256
```

## What the function does

`neuralsurgeon/snapshots.py`, `ns.check_snapshots` (after the study moved to [`ckp2_snapshots.py`](ckp2_snapshots.py)). It reports and changes nothing.

1. **Is there a break?** It walks from snapshot to snapshot. *Books:* Adam's squares follow from the recorded gradients, its step count from the steps, its average has an upper limit, and a weight cannot get further than its recorded updates. *Jumps:* loss, gradient, inputs, learning rate. *With model and
   examples:* a higher loss on the same examples, units that fell silent, less variety among units.
2. **If so, does the damage that is left cost more than the steps that going back throws away?** Added up: Adam's memory and step count (calculated), the steps by which the loss is behind its own course, silent units, lost variety. More if the learning rate has dropped or is falling.

Twelve limits and nine other fixed numbers were set on the 16 kinds of the practice half (206 runs with the healthy ones). On these, moderate changes of one number at a time gave 288 to 316 lost steps, against 293. Without the calculated part of Adam's memory it is 433, without the loss that is behind 388.

## The gate (the 16 other known kinds, 9 cases each; 100 healthy worlds; all worlds new)

One version of the function was measured, and it passed.

| Asked | Result |
|---|---|
| The best outside opponent loses at least 100 steps more than `perfect` | 155 more |
| The function closes at least half of that | **66%** |
| Newest snapshot named in at least 95 of 100 healthy cases | **99** |

| | Average lost steps, 16 kinds | Unsafe choices of 144 | Healthy runs left alone |
|---|---|---|---|
| `perfect` | 204 | | |
| **the function** | **256** | 3 | 99 |
| `files-only` (ours, without model and examples) | 278 | 2 | 99 |
| `best-loss` | 359 | 12 | 88 |
| `simple-check` (ours, always back) | 413 | 1 | 95 |
| `detectors` (what users have today) | 422 | 17 | 95 |
| `jump` | 513 | 19 | 93 |
| `newest` | 757 | 47 | 100 |

**The gate does not ask for everything that the hidden run asks for. By its numbers F2 is in doubt:**

- Against `detectors`, `newest` and `jump` the lead is significant. **Against `best-loss` it is not** (p = 0.24; F2 needs it against all four).
- Most of the lead over `best-loss` comes from one kind, `noisy_gradients` (1,164 steps). Without it the averages are 259 and 291.
- `best-loss` is better on 5 of the 16 kinds, most on `missing_code` (151 steps) and `missing_logarithm` (71).

The gate was registered as it is, the function has passed it, and so the function is frozen as it is. It is not improved on kinds that have now been seen.

## Known before the hidden run

- **A mistake in the judge, found by the second counter.** Averages that are equal but were stored as slightly different decimal numbers did not share their rank, which moved nine p-values a little (0.2439 instead of 0.2368, for example). No answer changed. Corrected before this freeze, with a test; since then the two
  programs agree in all 926 numbers. `gate/version1.sha256` holds the digests from before the correction.
- The author of the second counter had read three sample cases besides the rules.
- `detectors` ignores findings from before the oldest snapshot. That is in its favour.
- The gate kinds were not used to build the function, but whoever built it knew their list. The hidden kinds will be the real test.
- Fewer than one drawn world in three is fit to measure (814 drawn for 244 cases). V5 is demanded of every world, so it can hardly fail.
- One of the 207 practice cases is missing: the package was being edited when it started.

## What comes next, in this order

1. A separate AI session gets [`CKP2_FAULT_BRIEF.md`](CKP2_FAULT_BRIEF.md) and `ckp2_faults.py`, nothing else, and writes `ckp2_new_faults.py` (empty in this commit).
2. `python ckp2_faulttest.py OUT` tests them in nine practice worlds and names the first 12 without a fault of construction.
3. They are committed together with the number of a tile of the Go checksum database that does not exist yet.
4. Case number i in the order "for number 0 to 17, for each kind in order" (family: number // 3 modulo 3), then `healthy` 0 to 99 (family: number modulo 3), families in the order connected, convolution, transformer: seed = first 8 hexadecimal digits of SHA-256(`ckp2|<commit of the faults>|<SHA-256 of the
   tile>|i`), i from 1, read as a number.

```bash
OUT=benchmarks/checkpoint_check/ckp2/hidden
python experiments/checkpoint_check/ckp2.py run $OUT $OUT/seeds.json CASE     # all 316 cases
python experiments/checkpoint_check/ckp2_judge.py test $OUT
python experiments/checkpoint_check/ckp2_recount.py $OUT $OUT/test.json --hidden
```

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. The raw files are committed before they are counted.
