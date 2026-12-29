# CKP-2: results

Date: 2026-12-29. Plan: [CKP2_REGISTRATION.md](CKP2_REGISTRATION.md). [Freeze](CKP2_FREEZE.md) `4c5e24f`, [new faults](ckp2_new_faults.py) `9b18a5f`, all raw files `8119fe8`. Everything is invented: small networks, trained from zero on one computer. It says nothing about large training runs.

**The answer: no new function.** On faults it had never seen, `check_snapshots` was no better than a simple habit: going back to the snapshot with the lowest loss on the same held-out examples (`best-loss`). Both lost about 205 steps on average, a perfect choice 143. Only 61 steps were left to win; the plan asked for at least 100.

| | Question | Result | |
|---|---|---|---|
| **F1** | Leaves healthy runs alone? | newest snapshot in **100 of 100** (needed: 95), in all three families | **holds** |
| **F2** | Better than what one has? | better than `detectors`, `newest` and `jump`, **not better than `best-loss`** (p = 0.97); closes −3% of the distance to `perfect` (needed: 50%) | **"nothing to win"** |
| **F3** | Safe? | a damaged snapshot that cost 100 steps or more in **9 of 216** cases, 4.2% (allowed: 10%); worst family 5.6%, worst kind 17% | **holds** |
| **F4** | Is the damage estimate worth having? | 206 steps against 358 for always going back, p = 0.004 | **holds** |

**One condition for the study was not met: V1 is broken in 3 of 216 cases** (see below). By the letter of the plan the study is then worth nothing. So it supports no claim in favour of the function, and it would not have done so without these cases either.

## New kinds (11 of 12 count, 18 cases each)

| | Average lost steps | Unsafe choices of 216 | 100 steps or more worse than `perfect`, of 216 | Healthy runs left alone | Steps thrown away per healthy run |
|---|---|---|---|---|---|
| `perfect` (yardstick) | 143 | | | | |
| **`best-loss`** | **204** | 11 | 33 | 89 | 15 |
| **the function** | **206** | 9 | 27 | **100** | **0** |
| `files-only` (ours, without model and examples) | 237 | 15 | 33 | 100 | 0 |
| `simple-check` (ours, always back) | 358 | 3 | 89 | 96 | 25 |
| `jump` | 359 | 25 | 54 | 92 | 59 |
| `detectors` (what users have today) | 361 | 29 | 55 | 99 | 9 |
| `newest` | 587 | 68 | 68 | 100 | 0 |

| The function against | Saved | Kinds better / worse / equal | p (Holm) |
|---|---|---|---|
| `newest` | 381 | 9 / 2 / 0 | 0.020 |
| `detectors` | 156 | 10 / 0 / 1 | 0.008 |
| `jump` | 153 | 10 / 1 / 0 | 0.009 |
| **`best-loss`** | **−2** | **7 / 4 / 0** | **0.97** |

| Kind | function | `best-loss` | `detectors` | `newest` | `perfect` |
|---|---|---|---|---|---|
| `labels_filled_with_zero` | 279 | 302 | 337 | 311 | 254 |
| `wrong_memory_order` | 410 | **357** | 501 | 654 | 330 |
| `summed_momentum` | 303 | **244** | 374 | 820 | 202 |
| `forgotten_ascent` | 492 | 500 | 509 | 958 | 349 |
| `held_inputs` | 157 | 188 | 178 | 154 | 127 |
| `lost_page` | 242 | 248 | 519 | 961 | 167 |
| `leaking_memory` | −139 | **−214** | −78 | 513 | −267 |
| `second_optimizer` | 1 | 3 | 294 | 624 | 1 |
| `misaligned_labels` | 200 | **161** | 299 | 156 | 117 |
| `wrong_zero_point` | **271** | 381 | 994 | 1,246 | 251 |
| `gradients_of_the_neighbour` | 47 | 74 | 47 | 59 | 47 |
| `underflowed_memory` (harmless, does not count) | −272 | −403 | −77 | −300 | −409 |

Bold: more than 35 steps better than the other of the two. Below zero: the run was ahead of the undisturbed one, because larger steps helped it.

## What it means

- **The habit is hard to beat.** In 175 of 216 cases the function and `best-loss` were equally good, in 25 the function was better, in 16 `best-loss`.
- **The gate had warned.** There the function was 103 steps better, but not significantly (p = 0.24), and most of that came from one kind. The new faults had no such kind.
- **What the function does better is small:** it left all 100 healthy runs alone, `best-loss` 89. But `best-loss` mostly went back by one snapshot only, 15 steps per healthy run on average, and the plan did not ask for this difference.
- **Finding the break still works:** named exactly in 162 of 216 cases, seen nowhere in 49. In 46 of those 49 the choice was less than 100 steps worse than the best one.
- **The existing detectors are the weak spot.** Going back to before the first finding of `ns.analyze` cost 361 steps, 157 more than comparing the snapshots on the same examples. The detectors were not made for this question.
- CKP-1 had found a clear lead over `best-loss` (383 against 634 steps), in fully connected networks only, with other faults. It was not repeated here. Why, this study cannot say.

## What follows, as registered

- **No function.** `ns.check_snapshots` and the command `neuralsurgeon snapshots` are removed from this branch; they never were on `main`. The code is kept with the study, as [`ckp2_snapshots.py`](ckp2_snapshots.py). The simple form is no way out: its F2 does not hold either.
- **The recommendation is the habit:** compare the stored snapshots on the same held-out examples and go back to the one with the lowest loss. That needs no new method. With the limits named here, it is a recommendation from small invented worlds. The owner agreed to a short tip in the README ("Which snapshot to go back to").
- The function is not improved on these faults and tried again. They have now been seen.

## Is it valid?

| | |
|---|---|
| **V1** | **broken in 3 of 316 cases** (all three with faulty labels). The fault changed nothing at all |
| **V2** | the choosing programs get the run directory, the model and the examples; a test checks that they get nothing else |
| **V3** | all 42 digests unchanged when the raw files were complete |
| **V4** | the second program compared 965 values: every number is the same. Three texts differ, the names in the list of broken cases (`V1 …` against `…`) |
| **V5** | no violation: up to the fault every recorded run equals the unrecorded one |

**What went wrong with V1.** In these three worlds nearly every example belongs to one class (99.7% to 100%). Whoever mixes up labels there swaps equal ones. The plan never demanded that a world has all its classes; that is a mistake in our worlds, not in the faults. The test of construction used only nine worlds and missed it. 35 of the 316 worlds
have a class with 95% or more of the examples, none of them a transformer.

**Does the answer depend on it? No** ([afterwards.json](../../benchmarks/checkpoint_check/ckp2/hidden/afterwards.json), calculated after the result was known):

| | Cases | Function | `best-loss` | `perfect` | Left to win | F2 |
|---|---|---|---|---|---|---|
| all | 216 | 206 | 204 | 143 | 61 | nothing to win |
| without the three | 213 | 209 | 207 | 146 | 61 | nothing to win |
| without worlds with a class of 95% or more | 192 | 220 | 223 | 161 | 62 | nothing to win |
| without worlds with a class of 90% or more | 179 | 216 | 217 | 152 | 65 | nothing to win |

F1, F3 and F4 hold in all four.

- **Some faults were weak.** The author of the faults had said so of three of the twelve. With weak faults there is less to win for anybody. But with the strong setting alone only 77 steps were left to win too.
- **Worlds are a selection:** 1,074 were drawn for 316 cases. Most others had nearly finished learning at step 1,500.
- The author of the faults is an AI session of the same kind as the one that built the function. It opened only its own folder.
- Small networks, invented tasks, one fault that is over after at most 50 steps, always a clean snapshot. Nothing follows for large models, mixed precision, several machines or real faults.

## Used

- 187,000 model tokens for the faults, 164,000 for the second counter (allowed: 200,000 each). Nothing was paid for.
- Hidden run: about 2 hours 10 minutes. It was stopped once by the time limit of its command, at 262 cases, and went on with the same seeds; finished cases were kept. The test of construction took 43 minutes.
- Seeds: from tile 293,720 of the Go checksum database, named and published 395 entries before it was complete ([announced.json](../../benchmarks/checkpoint_check/ckp2/hidden/announced.json)).
- One check of ten snapshots takes 0.2 to 0.4 seconds with these small networks; `best-loss` takes 0.1 to 0.2.

## To repeat it

The digests in `frozen.sha256` belong to commit `8119fe8`. Since then the function has moved and one import in `ckp2.py` with it; four hidden cases, run again with the moved code, give the same files, byte for byte.

```bash
OUT=benchmarks/checkpoint_check/ckp2/hidden
python experiments/checkpoint_check/ckp2_judge.py test $OUT
python experiments/checkpoint_check/ckp2_recount.py $OUT $OUT/test.json --hidden
python experiments/checkpoint_check/ckp2_afterwards.py $OUT
```
