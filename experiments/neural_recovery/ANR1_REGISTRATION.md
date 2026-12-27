# ANR-1: is there a choice to make when a training run fails?

Date: 2026-12-27. Status: **done, R2 and R3 hold** ([results](ANR1_RESULTS.md)). The learning task was changed before any fault was measured ([amendment 1](#11-amendment-1-the-learning-task-before-any-fault-was-measured)). First study of the [neural recovery program](../../docs/research/NEURAL_RECOVERY_PROGRAM.md).
Everything is invented: one tiny network, trained from zero on this computer. No language model, no stored checkpoint of any model is touched. The result says nothing about large training runs.

**The question:** do different faults need different responses, or is one response good enough for all of them? If one is enough, a system that chooses (ANR-2) is not worth building.

## 1. What was wrong with WS4 and WS4b

- **Going back cost almost nothing.** The network had learned nearly everything by step 300 of 1,500, and the fault came at 400. Lost steps could not hurt. Here the network must still be learning at the end.
- **The responses were told the cause.** In WS4b every response also removed the fault. Here no response is told anything: each one does the same whatever has happened.
- **Checkpoints were always fresh and clean.** Here that is true in one situation only.

## 2. The five situations

Training lasts T = 2,000 steps with Adam, batches of 64, always new data. The response comes at step 985 in every situation.

| | What happens | Checkpoints still held at step 985 |
|---|---|---|
| **S1** spike, checkpoint near | learning rate far too high in steps 980 to 984, then normal again by itself | 940, 960, 980 |
| **S2** spike, checkpoint far | the same | 0, 500 |
| **S3** bad data that comes again | the inputs of steps 980 to 999 are scaled up. They are part of the data: who goes back and reads the same data meets them again | 940, 960, 980 |
| **S4** old damage in the weights | at step 600 a share of the units in all hidden layers dies silently | 700, 800, 900, **all damaged** |
| **S5** old damage in the optimizer | at step 600 Adam's memory of the size of the gradients is blown up, and learning almost stands still | 700, 800, 900, **all damaged** |

S1 and S2 are the same fault. They differ only in the age of the checkpoint.

## 3. The responses

Each is used once, at step 985, without knowing the situation.

| | |
|---|---|
| `nothing` | go on |
| `back` | newest checkpoint, same data again |
| `back-far` | oldest checkpoint held, same data again |
| `back-new` | newest checkpoint, other data from there on (assumes that there is enough other data, without the fault) |
| `restart` | from zero with other data. Always works, always costs about 985 steps |
| `lr-cut` | a tenth of the learning rate for 100 steps |
| `reinit` | `reinit_dead` of NeuralSurgeon on all hidden layers: units that are silent for one batch start anew |
| `reset` | empty Adam's memory |
| `repair` | `reset` and `reinit` together |
| `repair-cut` | all three together |

The last two are the strongest opponents of any choosing: **do everything, ask nothing.** `repair` stands there without the cut because the cut alone costs up to about 90 steps.

## 4. What is measured

**Lost steps:** all steps executed until the run is as good as the undisturbed run of the same seed at step 2,000, minus the steps the undisturbed run needed for that. Steps that are repeated count.

- "As good" = loss on 8,192 fixed validation examples, measured every 20 steps, average of five measurements in a row, all after the response. The same rule is applied to the undisturbed run.
- A run ends at 4,000 executed steps. Who is not there by then has **not recovered**: the raw file says `null` with that status. For ranks and averages it counts as 4,000 executed steps, which is too kind to it; the tables give the number of such runs beside every average.

## 5. Practice, on seeds 200 to 204 only

1. **The network:** 32 inputs, three hidden layers of 128 units with ReLU, 4 classes, as in WS4. Learning rate: of 0.0003, 0.001 and 0.003 the one with the lowest loss at step 2,000.
2. **Still learning:** the loss at step 1,500 must be at least 3% above the loss at step 2,000 (median). The teacher network that makes the data gets 64, 128 or 256 hidden units: the first that fulfils this. If none does, the study stops and a new design is needed.
3. **Strength of each fault:** the first in the row with which `nothing` loses at least 400 steps (median).
   Spike ×10, ×30, ×100. Inputs ×10, ×50, ×200. Dead units 50%, 75%, 90%. Adam's memory ×10², ×10⁴, ×10⁶. If none does, the strongest is used and this is reported.

After that everything is frozen. The rule for the seeds (a public log entry that does not exist yet at the freeze, as in B6c) is part of the freeze commit. **30 hidden seeds: 15 for part 1, 15 for part 2.** That is 41 runs for each seed, 1,230 in all.

## 6. How it is judged

**Part 1 only names, part 2 only tests.** From part 1 come, by the lowest average of lost steps: for every situation the best response, the best that goes back (`back`, `back-far`, `back-new`, `restart`) and the best that does not;
and the **best single response** over all five situations. Part 2 tests exactly these names.

A difference counts if it is at least **100 steps** (5% of the training) in the median of the pairs of the same seed **and** significant (exact Wilcoxon signed-rank test, two-sided, 5%).

| | Question | Holds if |
|---|---|---|
| **R1** | Can a run be saved without going back where the checkpoints are far, bad or useless? | reported for each of S2 to S5: the best that does not go back loses fewer steps than the best that does (Holm over four) |
| **R2** | **Is there a choice to make?** | taking the best response of each situation loses fewer steps, averaged over the five, than the best single response everywhere |
| **R3** | Do the situations really differ? | in at least two situations different responses are best, and each beats the other in its own situation (Holm over the two) |

If the best responses of several pairs of situations differ, R3 is tested on the pair with the largest smaller advantage in part 1.

**Consequences, fixed now**

- **R2 and R3 hold:** ANR-2 (learning to choose, tested on kinds of faults never seen) is planned and registered separately.
- **One of them fails:** there is nothing to choose here. **ANR-2 is not built**, and the best single response is the result.
- R1 has no influence on this.

## 7. The study is worth nothing unless

| | |
|---|---|
| **V1** | `back` in S1 leads to exactly the undisturbed run, bit for bit, and loses exactly 5 steps, on every seed. This also tests the going back itself |
| **V2** | recording a run does not change it: same weights with and without the recorder (3 practice seeds) |
| **V3** | in S4 and S5 all three held checkpoints contain the damage, in S1 to S3 none does (read from the files of the run) |
| **V4** | in S3 `back` meets all 20 bad batches, `back-new` none after going back |
| **V5** | a second program, written without looking at the first, gets the same lost steps from the raw curves |

If `nothing` loses fewer than 100 steps in a situation (median of part 1), the fault did no harm there. The situation then leaves R1, R2 and R3 and is reported as such. With fewer than four left, R2 is "not measured".
Runs that crash for technical reasons are repeated with the same seed and listed. A loss that is not a number is a result: not recovered.

## 8. What we expect

S1 `back`; S2 one that does not go back; S3 `back-new`; S4 `reinit` or `repair`; S5 `reset` or `repair`. **R2 is open.** `repair` could be nearly as good everywhere, because it costs little where it is not needed. In that case the line ends here.

## 9. What it cannot show

- **S4 and S5 are built so that going back cannot work.** That `back` loses there is no finding. The only fair opponent there is `restart`, and it is among those that go back.
- The faults were picked by us, and picked to differ. Holding R2 would mean that choosing **can** pay, not that it does with the faults of real runs.
- The moment of the response is given. Noticing a fault, above all a silent one, is not tested. What the detectors report in the `nothing` runs is saved and reported, for ANR-2.
- One network, one task, one optimizer.

## 10. Costs and order

One computer, no tokens, no paid computing. WS4 needed 4 seconds for 1,500 recorded steps. At that speed the hidden runs take **at most about an hour** on four processes; more frequent measuring can make it longer.

Order: build with tests → practice → freeze → seeds → part 1 → names committed → part 2 → raw files committed before counting → counted twice → results.

**Start condition.** The program says ANR-1 starts when Chronos has tested the repairs of the recorder. That is not confirmed. This study does not depend on them: it holds its checkpoints in memory and never resumes a stored run. V1 and V2
test what it does use.

## 11. Amendment 1: the learning task, before any fault was measured

The first practice ([file](../../benchmarks/neural_recovery/anr1/practice_first.json)) ended at rule 2 of section 5: with none of the three teachers was the network still learning. The loss at step 1,500 was only 0.6 to 1.3% above the loss at
step 2,000. The registration demands a new design in this case. Seen until then: undisturbed runs, and a handful of single runs on seed 1 to test the program. **No response had been compared with another, and there is no hidden seed yet.**

Those single runs showed a second fault of the design: a run that only got other data from step 985 on "lost" 265 steps. Near the end of learning the loss jitters more than it falls, so the measure was mostly noise.

**Changed:**

- **8 inputs instead of 32. Learning rate 0.0003, teacher with 64 units, both fixed.** Chosen among 12 settings on undisturbed runs only, seeds 200 to 203 ([program](explore_task.py),
  [output](../../benchmarks/neural_recovery/anr1/explore_task.txt)).
- **Rules 1 and 2 of section 5 are replaced** by a check on five fresh practice seeds, 205 to 209: the loss at step 1,500 (average of five measurements) must be at least 5% above that at step 2,000, and a run that only gets other data from
  step 985 on may lose or win at most 50 steps (median of the sizes). If one fails, the study stops again.

**Not changed:** situations, responses, measure, strengths of the faults and how they are chosen, seeds, judgement, consequences.
