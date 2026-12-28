# ANR-2: results

Date: 2026-12-28. Plan: [ANR2_REGISTRATION.md](ANR2_REGISTRATION.md). [Freeze](ANR2_FREEZE.md) `38330f3`, [new faults](ANR2_FAULTS.md) `ec3dd10`, raw files `b11d62c`. Everything is invented: one tiny network, trained from zero on one computer. It says nothing about large training runs.

**The answer: not clearly enough. By the registered rule the line ends here.** On average over 12 kinds of faults it had never seen, `doctor` chose better than all three opponents, and it left every healthy run alone. But against `simple`, which only looks at the loss curve, it saves 43 steps. The plan
asked for 100.

| | Question | Result | |
|---|---|---|---|
| **D1** | Leaves healthy runs alone? | `nothing` in 100 of 100, 0 steps lost | **holds** |
| **D2** | At least 100 steps better than each opponent, on new kinds? | best single +424, `try` +153, **`simple` +43** | **does not hold** |
| **D3** | Broadly right? | 12 of 12 kinds (needed: 9) | **holds** |

## New kinds (12 kinds, 10 seeds, both forms)

| Average lost steps | All | Early | Late | Not recovered (of 240) | In a healthy run |
|---|---|---|---|---|---|
| **`doctor`** | **441** | 96 | 786 | 7 | **0** |
| `simple` | 483 | 109 | 857 | 17 | 101 |
| `try` | 594 | 204 | 983 | 21 | 198 |
| best single response (`back-new`) | 865 | 96 | 1,634 | | |
| `perfect` (yardstick) | 378 | 66 | 690 | | |

| `doctor` against | Saved | Kinds better / equal / worse | p (Holm) |
|---|---|---|---|
| best single response | 424 | 12 / 0 / 0 | 0.0015 |
| `try` | 153 | 12 / 0 / 0 | 0.0015 |
| `simple` | 43 | 7 / 4 / 1 | 0.039 |

The advantage over `simple` is probably real, but small. On the four known kinds the picture is the same: `doctor` 154, `simple` 233, `try` 421, `repair` 463, `perfect` 133. So `doctor` did not just learn four faults: it closes 40% of the distance to `perfect` on new kinds, against
79% on known ones.

## Where the steps are

- **Early faults:** `doctor` chose `back-new` in 120 of 120 cases. `simple` did so in 100 and missed the two kinds that do not show in the training loss in time (`huge_decay`, `noisy_gradients`). That cost it 153 and 14 steps, because `repair` helps there too.
- **Late faults** hold the rest. In 87 of 120 cases both choose the same, `repair`. `doctor` gains where it sees that nothing works and starts again: 8 cases, all of which `simple` did not bring back.
- **Three kinds nobody treats well when late:** `huge_weights` (`doctor` 1,791; starting again 1,127), `cloned_units` (1,630; 1,166), `lost_signs` (1,378; 1,084). In most of these cases the network still passed `doctor`'s test for "it learns", so it did not start again.

## What follows, as registered

- **`simple` is the recommendation, and the line ends. ANR-3 is not proposed.** `doctor` stays an experiment.
- The recommendation has a limit that the plan did not foresee: `simple` always acts. It suits a run that is **known** to be sick. In a healthy run it costs 101 steps.

## Seen afterwards; not tested

- **The bar was almost out of reach.** Even `perfect` saves only 106 steps against `simple` on these kinds, so D2 needed about 95% of all there was to win. That could be seen in practice (71 steps on the known kinds) and was written in the freeze; the rule was not changed. It means:
  *there is little to gain over a good simple habit in this small world*, not that diagnosis is useless.
- The useful part of `doctor` seems to be two yes/no questions: **is the run sick at all, and is the newest checkpoint clean?** With `back-new` for a clean one and `repair` otherwise, one gets 476 steps on these kinds, close to `simple`; the rest is noticing when to start again.
- Anyone who wants to use this needs only that check of a checkpoint. It would be a separate proposal with its own test on fresh faults.

## Is it valid?

| | |
|---|---|
| **W1, W2** | no violation in 320 cases with faults and 100 healthy ones |
| **W3** | all digests of the frozen programs unchanged; the choosing programs get only the permitted data |
| **W4** | the second program, written from the rules by a separate session, found no difference in any number |

- The author of the new faults is an AI session too. It opened only its task page and the interface (record of its tool calls); about 142,000 model tokens. New to the program does not mean surprising to the world.
- One network, one task, one optimizer. The moment of the decision was given. Faults that go on were left out.
- The hidden run took 60 minutes on four processes.

Files: [`benchmarks/neural_recovery/anr2/`](../../benchmarks/neural_recovery/anr2/README.md): `hidden/raw/`, `hidden/test.json` (all choices and averages), `hidden/recount.json`, `hidden/seeds.json`.
