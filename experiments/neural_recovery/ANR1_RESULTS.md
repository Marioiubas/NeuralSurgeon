# ANR-1: yes, there is a choice to make

Run on 2026-12-27 as registered in [`ANR1_REGISTRATION.md`](ANR1_REGISTRATION.md) with its [amendment 1](ANR1_REGISTRATION.md#11-amendment-1-the-learning-task-before-any-fault-was-measured), frozen in [`a44b06d`](ANR1_FREEZE.md). 30 hidden seeds, 1,230 runs.
Files: [`benchmarks/neural_recovery/anr1/`](../../benchmarks/neural_recovery/anr1/). One tiny network, invented data, faults picked by us. **It says nothing about large training runs.**

**No single response was good enough for all five faults. R2 and R3 hold, so by the rule fixed before the run ANR-2 may be planned.**

| | Question | Result |
|---|---|---|
| **R2** | Is there a choice to make? | **holds:** the right response in each situation saves 489 of 2,000 steps against the best single response (median; better on 15 of 15 seeds, p = 0.00006) |
| **R3** | Do the situations differ? | **holds:** for bad data `back-new` beats `reinit` by 1,755 steps, for dead units `reinit` beats `back-new` by 2,080 (15 of 15 each) |
| **R1** | Can a run be saved without going back? | **only where every checkpoint was damaged:** against starting anew, 1,145 steps saved with dead units (S4) and 605 with a damaged optimizer (S5). **Not** in S2 (115 worse) and S3 (1,575 worse) |

## Lost steps, average of the 15 seeds of part 2

In brackets: runs of 15 that had not recovered after 4,000 steps. Bold: named best in part 1.

| | S1 spike, near | S2 spike, far | S3 bad data | S4 dead units | S5 optimizer |
|---|---:|---:|---:|---:|---:|
| `nothing` | 1,265 (1) | 1,265 (1) | 1,797 (4) | 1,969 (11) | 1,780 (1) |
| `back` | **5** | **485** | 1,801 (4) | 1,986 (13) | 1,857 (3) |
| `back-far` | 45 | 985 | 1,830 (4) | 2,011 (14) | 1,974 (10) |
| `back-new` | 46 | 493 | **46** | 1,982 (12) | 1,812 (2) |
| `restart` | 1,038 | 1,038 | 1,038 | 1,038 | 1,038 |
| `lr-cut` | 1,331 (1) | 1,331 (1) | 1,841 (5) | 1,985 (13) | 1,807 (1) |
| `reinit` | 741 | 741 | 1,819 (3) | **−103** | 1,476 |
| `reset` | 707 | 707 | 1,733 (2) | 2,013 (13) | 455 |
| `repair` | 620 | 620 | 1,615 | 144 | **425** |
| `repair-cut` | 729 | 729 | 1,705 (3) | 191 | 476 |

**The checks.** V1 to V4 hold on all 30 seeds: going back gave exactly the undisturbed run every time. V5: two programs counted 1,500 lost steps without a difference.
(The command in the freeze file gives all seeds at once; then it also lists the seeds of the other part as "missing" in each file. That is no difference in a number.)

## What it means

- **"Do every repair, ask nothing" is the best single response** (685 steps on average), but it loses 1,615 steps after bad data, where going back and skipping the data costs 46.
- **Going back is still the first choice when a clean checkpoint exists,** even when that costs 485 repeated steps. This confirms WS4 and WS4b under harder conditions.
- **A lower learning rate never helped.** In WS4b it was good against scaled inputs, there with SGD and a network that had finished learning.
- Our prediction for S2 (a response that does not go back) was wrong. The others were right.

## Looked at afterwards, not registered

- **The advantage does not hang on one situation.** Leaving out any one of the five, the named responses stay at least 249 steps ahead of `repair` (smallest without S3).
- **One question may be enough: is the newest checkpoint clean?** If yes, `back-new`, if no, `repair`. That would lose 231 steps on average; the best response of each situation loses 172, `repair` everywhere 685. **ANR-2 has to beat this simple rule**, not only
  the single responses. Two groups found in the data they are measured on prove nothing yet.
- **The hard part is to notice.** Until the response the detectors reported the spike, the bad data and the dead units on 30 of 30 seeds. **The damaged optimizer was reported on 0 of 30**, by none of them, not even by the end. How often they give false alarms in
  undisturbed runs was not measured.
- **Reviving dead units ended ahead of the undisturbed run** (103 steps). Repeated on five practice seeds: 20 to 200 steps ahead. It depends on `reinit_dead` emptying Adam's memory for the revived units, which lets them learn in large steps at
  first: given the average memory of the living units instead, the same runs recover but lose 1,100 to 1,380 steps. In a healthy network `reinit` changed nothing (0 steps)
  ([program](after_revived_units.py), [output](../../benchmarks/neural_recovery/anr1/after_revived_units.txt)). Whether the lead would stay with a learning rate chosen for speed was not tested. It is no reason to damage a healthy network.

## Limits

- S4 and S5 were built so that no held checkpoint is clean. That `back` fails there is no finding; the comparison with `restart` is.
- Choosing was tested with the right answer known (from part 1). **That a system can find it is not shown.** This is the question of ANR-2.
- The moment of the response was given. In S4 and S5 it came 385 steps after the damage.
- One network, one task, one optimizer, one strength for each fault.

## What follows

ANR-2 can be planned and registered separately. From this study it should take: faults it has never seen, the simple rule above as an opponent, false alarms on healthy runs, and first of all **a detector for a damaged optimizer**, because nobody can choose
the right response to a fault nobody reports.
