# CKP-1: results

Date: 2026-12-28. Plan: [CKP1_REGISTRATION.md](CKP1_REGISTRATION.md). [Freeze](CKP1_FREEZE.md) `4d45411`, [new faults](CKP1_FAULTS.md) `0b29b6b`, all raw files `ea67139`. Everything is invented: small networks, trained from zero on one computer. It says nothing about large training runs.

**The answer: yes, in this small world. All three rules hold.** From one training run alone, without healthy runs to compare with, `check` named a good checkpoint on 12 kinds of faults it had never seen, in worlds it had never seen. It lost 383 steps on average; the best habit lost 634, a perfect
choice 318. It gave no false alarm in 100 healthy runs.

| | Question | Result | |
|---|---|---|---|
| **K1** | Leaves healthy runs alone? | newest checkpoint in **100 of 100** (needed: 95) | **holds** |
| **K2** | Better than each habit, and closes half of the distance to `perfect`? | better than all three; closes **80%** | **holds** |
| **K3** | Safe? | a damaged checkpoint that cost 100 steps or more in **18 of 252** cases, 7.1% (allowed: 10%); worst kind 29% (allowed: 50%) | **holds** |

## New kinds (12 kinds, 21 cases each)

| Average lost steps | All | Weak | Middle | Strong | Not recovered (of 252) | Healthy runs left alone |
|---|---|---|---|---|---|---|
| **`check`** | **383** | 182 | 431 | 534 | 1 | **100 of 100** |
| `best-loss` | 634 | 219 | 748 | 935 | 18 | 73 |
| `jump` | 756 | 231 | 841 | 1,197 | 34 | 100 |
| `newest` | 1,008 | 248 | 1,096 | 1,681 | 57 | 100 |
| `perfect` (yardstick) | 318 | 136 | 358 | 461 | | |

| `check` against | Saved | Kinds better / worse | p (Holm) |
|---|---|---|---|
| `newest` | 626 | 11 / 1 | 0.0020 |
| `jump` | 374 | 11 / 1 | 0.0020 |
| `best-loss` | 252 | 12 / 0 | 0.0015 |

| Kind | `check` | `best-loss` | `jump` | `newest` | `perfect` | Unsafe |
|---|---|---|---|---|---|---|
| `shuffled_units` | 432 | 447 | 615 | 903 | 378 | 10% |
| `label_leak` | 346 | 474 | 415 | 669 | 290 | 5% |
| `lost_friction` | 24 | 156 | 438 | 816 | 7 | 0 |
| `offset_gradients` | 397 | 680 | 1,054 | 1,157 | 353 | 10% |
| `low_rank` | 425 | 745 | 1,002 | 1,810 | 425 | 0 |
| `running_total` | 543 | 738 | 531 | 963 | 456 | 19% |
| `swapped_moments` | 331 | 935 | 920 | 920 | 282 | 0 |
| `unscaled_loss` | 350 | 1,041 | 1,392 | 1,439 | 350 | 0 |
| `swapped_columns` | 376 | 428 | 410 | 594 | 266 | 5% |
| `reset_layers` | 518 | 537 | 617 | 1,186 | 421 | 10% |
| `one_bit_gradients` | 370 | 914 | 1,190 | 1,190 | 327 | 0 |
| `restarted_counter` | **478** | 515 | 488 | **455** | 267 | **29%** |

No kind was harmless, so none left K2.

## Where it is good, and where not

- **Finding the break works.** In 219 of 252 cases it named exactly the hundred steps in which the fault began; 4 times it named others, 29 times it saw nothing, and those faults had done almost nothing (at most 40 steps).
- **Judging the damage is the weak half.** Most of the 37 cases that cost 100 steps or more against the best choice are of this sort: the break was found, but the damage was estimated too low (it stayed with a damaged checkpoint) or too high (it threw away good work).
- **`restarted_counter` is where it fails.** It saw the wrong step count in all 21 cases, thought it harmless and went back once. In 6 cases that cost 100 steps or more, once 1,580. Here `newest` was better by 23 steps.
- `perfect` itself loses 318 steps: most of the loss is the way back to a clean checkpoint, which no choice avoids.

## What follows, as registered

A check of checkpoints may be **proposed** as an experimental function of NeuralSurgeon. It would only report, never go back by itself. **It needs its own yes; nothing under `neuralsurgeon/` was changed.** It would be new code with its own tests: this program is written for small fully connected
networks with Adam, a record of loss and gradient size for every step, and a known plan of the learning rate.

That proposal, with its own test, is [CKP-2](CKP2_REGISTRATION.md). It did not pass ([results](CKP2_RESULTS.md)).

## Seen afterwards; not tested

- Going back whenever a break is seen, without estimating the damage, would have cost 454 steps: still less than every habit, and 71 more than `check`. The estimate helps, but finding the break does most of the work.
- That simpler rule would have made `restarted_counter` 463 instead of 478, so the estimate for Adam's step count is worth nothing as it is.

## Is it valid?

| | |
|---|---|
| **V1** | no violation in 352 cases: every checkpoint before the fault is the undisturbed one, every later one differs |
| **V2** | the choosing programs get one object with the record, the ten checkpoints, the settings and the examples; a test checks that it holds nothing else |
| **V3** | all digests of the frozen programs unchanged |
| **V4** | the second program, written from the rules by a separate session, compared 3,368 stored numbers and all results: no difference |
| **V5** | 20 steps (allowed: 60) over the 100 healthy worlds. It could not fail: a world is only used if it holds there |

- **Worlds are a selection.** 1,564 were drawn for 352 cases. Most of the others had almost finished learning at step 1,500; there, nothing could have been measured. Worlds with a sudden drop of the learning rate are rare among the used ones (6 of 100 healthy, 21 of 252 faulty).
- The author of the faults is an AI session of the same kind as the one that built `check`. It opened only its task page and the interface. New to the program does not mean surprising to the world.
- Small fully connected networks, invented tasks, Adam, one fault that is over after at most 50 steps, and always a clean checkpoint to go back to. Nothing follows for transformers, for real faults or for faults that go on.
- Used: 155,000 model tokens for the faults and 141,000 for the second counter (allowed: 200,000 each); about 95 minutes on one computer for the hidden run, not 35 to 70 as planned, because so many worlds had to be drawn.
