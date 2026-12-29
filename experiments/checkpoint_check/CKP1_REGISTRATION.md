# CKP-1: which checkpoint is still clean?

Date: 2026-12-28. Status: **approved by the owner on 2026-12-28; built, [frozen](CKP1_FREEZE.md) and run. [All three rules hold](CKP1_RESULTS.md).** It is a question of its own, not ANR-3: that line ended with [ANR-2](../neural_recovery/ANR2_RESULTS.md).
Everything is invented: tiny networks, trained from zero on this computer. No language model is trained. The result says nothing about large training runs.

**The question:** something may have gone wrong in a training run, some time ago. Ten checkpoints are there. Can a program name the newest one that is safe to go back to, **from this one run alone**: without healthy runs to compare with, on networks and tasks it was not
set up for, and on kinds of faults it has never seen?

## 1. Why not simply use what ANR-2 had

`doctor` judged the newest checkpoint correctly in all 320 cases with a fault and called none of 100 healthy runs sick. But it compared with ten healthy runs of **the same task and network at the same step**. In practice nobody has those. Testing it again would answer nothing.
Also seen there: the loss of a checkpoint is not enough. Looking at the loss alone, `doctor` would have noticed 85 of 160 damaged checkpoints. (Counted afterwards in the raw files of ANR-2.)

## 2. What others have

From search summaries and abstracts; the papers were not read in full.

- It happens: the team of [K2-Horizon](https://arxiv.org/pdf/2611.21003) resumed several times from a nearby checkpoint, met the same spike each time, and got past it only after going back much further. [PaLM](https://arxiv.org/pdf/2204.02311) was restarted from about 100 steps before a spike.
- Damage can be silent: [Altenbernd and others](https://arxiv.org/abs/2604.00726) and [Ma and others](https://arxiv.org/abs/2502.12340) put errors into the training of language models and found spikes, but also lasting drift of the weights. The detectors we found look at the step that is running, not at checkpoints
  that are already stored.
- [Checksums](https://arxiv.org/html/2511.18323v1) show that a file has changed since it was written. They cannot show that it was written from a damaged network.
- An older [report](https://www.osti.gov/servlets/purl/1256569) trained a classifier to recognise damaged checkpoints, for scientific simulations.
- Not found in a short search: a test of choosing among stored checkpoints without healthy runs to compare with, on unseen faults, in lost computing. That is a gap in one search, not proof that there is none.

## 3. The case

One case = one run up to step 1,500, then one decision: go back to one of the ten held checkpoints (every 100 steps, from 600 to 1,500) and go on with new data. The newest is the state at the decision, so choosing it means "nothing is wrong".

- **Every case has its own world**, drawn at random: 8, 16 or 32 inputs; 2, 4 or 10 classes; 2, 3 or 4 hidden layers; 64, 128 or 256 units; ReLU, GELU or tanh; Adam or AdamW; batches of 32, 64 or 128; one of three learning rates; constant, warm-up then falling, or falling to a tenth at one
  step. A planned change of the learning rate is not a fault, and a program must not take it for one.
- **Fit to measure:** a drawn world is used only if its undisturbed run still improves by at least 5% from step 1,500 to 2,500 and other data change the needed steps by at most 60. Otherwise the next one is drawn. Checked before any fault is put in; how many are thrown away is reported.
- **Fault:** begins at a random step from 701 to 1,450 and is over after at most 50 steps. So two to nine checkpoints are clean. Each kind has three strengths, used equally often. Weak ones may do no harm; then throwing away good steps is the mistake.
- **Healthy cases:** no fault.

**Measure.** Lost steps as in ANR-1 and ANR-2: executed steps until the average of five validation losses in a row is as good as at the end of the undisturbed run (step 2,500), minus what the undisturbed run needs. The steps thrown away by going back count. Not recovered after 5,000
executed steps = `null`, counted as the limit. For every case with a fault, going on is measured from each checkpoint from the newest clean one up to the newest, so every choice can be looked up. A choice of something older counts 100 steps more for each checkpoint.

## 4. What a program may see

The record of this run up to step 1,500 (training loss, gradient size, learning rate, average and spread of the inputs, for every step), the ten checkpoints (weights and optimizer), the settings of the run (network, optimizer, planned learning rate) and 2,048 examples. **Not:** whether there is a
fault, its kind, strength or beginning, the validation loss, the undisturbed run, or any other run of the same world. Fixed numbers (tolerances) may be set on practice worlds.

| Program | |
|---|---|
| **`check`** | what we build: examines each checkpoint (loss, silent units, sizes of weights, Adam's memory against the gradients now) and looks for a break in this run's own course |
| `newest` | always the newest checkpoint. What is done by default |
| `jump` | the newest checkpoint before the first jump of the training loss; no jump: the newest |
| `best-loss` | the checkpoint with the lowest loss on the 2,048 examples |
| `perfect` | the best checkpoint of each case, picked afterwards. Only a yardstick |

`jump` gets the settings that work best in practice.

## 5. Who knows what, and when

1. **Practice.** The 18 kinds of ANR-1 and ANR-2 are known, so they are practice only. Six to build (`spike`, `data`, `units`, `memory`, `coarse_weights`, `shifted_classes`), the other twelve to check, always in fresh worlds.
2. **Gate**, on the twelve, 10 cases each, and 100 healthy worlds. All three must hold, with at most three versions of `check`; otherwise the study ends there:
   - **there is something to win:** the best of the three opponents loses at least 100 steps more than `perfect`, on average. (ANR-2 lacked this check: its bar was almost as high as everything there was to win.)
   - `check` closes at least half of that distance;
   - `check` names the newest checkpoint in at least 95 of 100 healthy cases.
3. **Freeze:** all programs committed and pushed.
4. **Only then a separate AI session invents 14 new kinds**, at least three each from data, weights, optimizer and a disturbed step, three strengths each, usable in every world. It gets the interface, the worlds and the 18 known kinds, but not `check`, not our reasons, not this plan.
   A script tests them on practice worlds; the first 12 without a fault of construction are used. With fewer than 8 the study ends.
5. The faults are committed, then the hidden seeds are drawn from a public log entry that does not exist yet.

**Hidden run:** 12 kinds with 21 cases each (seven for each strength) and 100 healthy cases, every case in a new world.

## 6. How it is judged

| | Question | Holds if |
|---|---|---|
| **K1** | Does it leave healthy runs alone, in worlds it does not know? | the newest checkpoint in at least 95 of 100 healthy cases |
| **K2** | **Is it better than habits?** | against **each** of `newest`, `jump`, `best-loss`: fewer lost steps, significant; and it closes at least half of the distance between the best of them and `perfect` |
| **K3** | Is it safe? | in at most 10% of the cases with a fault it loses 100 steps or more **because the chosen checkpoint is damaged**, and for no kind in more than half |

- The unit is the kind of fault: one number for each, the average over its 21 cases. Exact Wilcoxon signed-rank test over the kinds, two-sided, 5%, Holm over the three opponents.
- Kinds with which `newest` loses fewer than 50 steps on average did no harm; they leave K2 and are reported.
- If on the hidden kinds the best opponent is less than 100 steps from `perfect`, K2 is answered with "nothing to win", not with "holds" or "fails".
- "Because the checkpoint is damaged": a later start than the newest clean checkpoint, and at least 100 steps more than from that one.
- Reported beside it, without influence: strengths apart; how often it goes back too far and what that costs; how many steps after the fault it is noticed; every choice of every program.

**Consequences, fixed now**

- **All hold:** a check of checkpoints may be **proposed** as an experimental function of NeuralSurgeon. It would only report, never go back by itself. It needs its own yes.
- **K1 fails:** it must not be used; false alarms throw away good work.
- **K2 fails or K3 fails:** the best opponent is the recommendation and the study is closed.

## 7. The study is worth nothing unless

| | |
|---|---|
| **V1** | every checkpoint before the fault equals the one of the undisturbed run, every later one differs |
| **V2** | a program that chooses gets only what section 4 allows |
| **V3** | the frozen programs are unchanged since before the new faults existed (digests) |
| **V4** | a second program, written from the rules by a separate session, gets the same numbers |
| **V5** | going on with new data from the undisturbed checkpoint at step 1,500 changes the needed steps by at most 60 (median over all hidden worlds) |

## 8. What we expect

**K1 is the hardest.** Without healthy runs to compare with, noise and a planned change of the learning rate look like a break. Adam's memory should give strong signs, because a fault stays visible there for hundreds of steps. Damage that only slows learning, such as copied or rounded units, may go
unnoticed. `best-loss` could be a strong opponent.

## 9. What it cannot show

- The worlds differ, but all are small fully connected networks with invented tasks and Adam. Nothing follows for transformers or for real faults.
- One clean checkpoint is always there. Whether to start again is not asked.
- The author of the faults is an AI session of the same kind as the one that builds `check`.
- Faults that go on are left out: going back does not remove a cause.

## 10. Costs and order

One computer, no paid computing. The hidden run executes about 3 million training steps; at the speed of ANR-2 that is roughly 35 minutes on four processes, with larger networks perhaps twice as long. The gate costs about half of it for each version.

**Model tokens, two separate sessions:** the new faults at most 200,000 (ANR-2: 142,000); the second counter at most 200,000 (ANR-2: 157,000).

Order: build with tests → practice and gate → freeze → new faults → test of the faults → seeds → run → raw files committed → counted twice → results. Nothing under `neuralsurgeon/` is changed.
