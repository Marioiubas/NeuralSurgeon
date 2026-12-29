# CKP-2: a check of stored checkpoints as an experimental function

Date: 2026-12-28. Status: **registered; the owner approved building and running on the same day.** Done, not passed: [results](CKP2_RESULTS.md).

[CKP-1](CKP1_RESULTS.md) allowed to *propose* such a function. This is the proposal, with the test it has to pass first. Everything is invented and runs on one computer.

**Question:** does a function that gets only what NeuralSurgeon records today name the snapshot to go back to, for three families of networks, on faults it has never seen, better than what users have now?

## 1. What the user gets

```python
report = ns.check_snapshots("runs/my-run")  # from the files alone
report = ns.check_snapshots("runs/my-run", model, batches=held, loss_fn=loss)  # sees more
```

```bash
neuralsurgeon snapshots runs/my-run
```

| In the report | |
|---|---|
| each snapshot | `before the break`, `after the break` or `cannot tell`, with the signs and their numbers |
| the break | between which two snapshots, how clear |
| the damage | estimated steps, in parts, always called an estimate |
| the advice | `go on`, `go back to N` or `cannot tell` |

- **It only reports.** It never loads anything into the user's model, never writes to the run and never goes back by itself. Not part of `analyze`, the web page or the MCP server.
- **It says what it did not check.** A missing number is `null` with a reason, never "fine". No sign found means "no break found", not "healthy".
- Marked *experimental*. No default of NeuralSurgeon changes.

## 2. How it is to work

**First: do the books balance?** Nothing to tune, no healthy run needed.

- Adam's squares follow exactly from the recorded gradients, for each tensor on its own. **Tried in a throwaway trial** with the recorder as it is (`profile="standard"`): from one snapshot to a later one they differ by less than 0.000001 (log10), for a small fully connected network, a convolutional one and a
  transformer, also with gradient clipping and AdamW.
- Adam's step count, and how far a weight can move in so many steps.

**Second: jumps and losses,** as in CKP-1: loss, gradient, inputs; with model and examples also the loss on the same examples and units that fell silent.

**Third: the damage.** This was the weak half of CKP-1. For Adam's memory and step count it can be *calculated*: both decide how large the coming steps are, and both fade at a known speed. Tried on the 21 `restarted_counter` cases of CKP-1, which are known by now: the average falls from 454 to
357 lost steps (best possible: 267). That is an idea with a first sign, not a result. For damaged weights, the course of the loss since the break is used.

## 3. What it cannot do, known now

| | It then says |
|---|---|
| `profile="light"` records gradients every tenth step | books `not checked` |
| SGD and other optimizers without Adam's squares | that part `not checked` |
| Only 3 snapshots are kept by default (`keep_snapshots`) | how far back it could look |
| A fault that began before the oldest snapshot, or that goes on | it cannot know; the page of the function says so |

## 4. The test

**Case, measure and fit rule as in [CKP-1](CKP1_REGISTRATION.md), section 3:** decision at step 1,500, ten snapshots, own random world each, fault over after at most 50 steps, lost steps against the undisturbed run, not recovered = `null`, counted as the limit. New:

- **Three families, a third each:** fully connected, convolutional (images of 8 × 8), transformer (short sequences, next symbol). All tiny, trained from zero on invented tasks. No existing model is trained further.
- Adam or AdamW; with or without gradient clipping; learning rate constant, warm-up then falling, or falling at one step.
- **The run is recorded by `ns.inspect`. The function gets the run directory, the model and 2,048 examples, nothing else.** What is tested is the code that would be shipped, not a copy.

| Opponent | |
|---|---|
| `detectors` | **what users have today:** `ns.analyze`; the newest snapshot before the earliest finding that names a step and is at least a warning; none: the newest |
| `newest`, `jump`, `best-loss` | as in CKP-1 |
| `simple-check` | our own function without its damage estimate: always back to before the break |
| `files-only` | our function without model and examples; reported, no rule |
| `perfect` | yardstick |

**Order:** practice with the 32 kinds known by now, half to build and half for the gate, always in new worlds → gate → freeze → **only then a separate AI session invents 14 new kinds** (at least three each of data, weights, optimizer, step; three strengths; usable in all three families; it sees neither the
function nor this plan) → test of construction, the first 12 are used, fewer than 8 end the study → seeds from a public log entry that does not exist yet → hidden run → raw files committed → counted twice.

**Hidden run:** 12 kinds × 18 cases (six in each family, two of each strength) = 216, and 100 healthy runs (34 fully connected, 33, 33).

**Gate**, at most three versions, otherwise the study ends: the best of the four outside opponents loses at least 100 steps more than `perfect`; the function closes at least half of that; at least 95 of 100 healthy runs left alone.

## 5. How it is judged

| | Question | Holds if |
|---|---|---|
| **F1** | Leaves healthy runs alone? | newest snapshot in at least 95 of 100, and in at least 30 in every family |
| **F2** | Better than what one has? | against **each** of `detectors`, `newest`, `jump`, `best-loss`: fewer lost steps, significant; closes at least half of the distance between the best of them and `perfect` |
| **F3** | Safe? | at most 10% of the faulty cases lose 100 steps or more because the chosen snapshot is damaged; at most 15% in any family; no kind more than half |
| **F4** | Is the damage estimate worth having? | fewer lost steps than `simple-check`, significant |

- Unit, test and exceptions as in CKP-1: one average per kind, exact Wilcoxon signed-rank test, two-sided, 5%, Holm over the four opponents of F2. F4 is one test of its own. Kinds that cost `newest` less than 50 steps on average leave F2 and F4. Less than 100 steps to win: "nothing to win".
- Reported beside it: families, strengths and plans of the learning rate apart; how good the damage estimate is; `files-only`; running time.

**Consequences, fixed now**

- **F1–F4 hold:** the function is offered to the owner as an experimental part of NeuralSurgeon, on a branch. The owner decides and merges.
- **Only F4 fails:** the simpler function is judged by F1–F3 with the same files. If they hold for it, that one is offered; it names the break and gives no estimate.
- **F1 fails:** no function. **F2 or F3 fails (for both forms):** no function; the best opponent is recommended.
- One family fails F1 or F3 and the others do not: no function for all. A narrower one would need a new test.

**Before it is offered, tests must also show:** the run directory is the same, byte for byte, afterwards; model, optimizer and random state are untouched; damaged or missing files, a run that is still going on, several optimizers, frozen weights and unknown optimizers give `cannot tell` with a reason.

## 6. The study is worth nothing unless

| | |
|---|---|
| **V1** | every snapshot before the fault equals that of the undisturbed run, every later one differs |
| **V2** | the choosing programs get only what section 4 says |
| **V3** | function and test programs are unchanged since before the new faults existed (digests) |
| **V4** | a second program, written from the rules by a separate session, gets the same numbers |
| **V5** | recording changes nothing: the recorded run has the same weights as the unrecorded one up to the fault |

## 7. What we expect

The books should hold in all families. Transformers are the open point: their loss is noisier and their damage may heal differently, so false alarms (F1) and the estimate (F4) are the likeliest to fail. `best-loss` was the strongest opponent in CKP-1.

## 8. What it cannot show

Tiny networks, invented tasks, faults invented by an AI session of the same kind as the one that builds the function, always one clean snapshot. A pass allows the word *experimental*, nothing more; large models, several machines, mixed precision and real faults stay untested.

## 9. Costs

- **Computing:** one computer, nothing paid. In the trial a step of the convolutional network took about 4 times, one of the transformer about 7 times as long as one of the fully connected network. Going by CKP-1: **hidden run about 5 to 6 hours, gate about 3 to 4 hours per version.** The raw files are saved in between.
- **Model tokens, two separate sessions:** new faults at most 200,000 (CKP-1: 155,000); second counter at most 200,000 (CKP-1: 141,000).
- **Repository:** first `main` is merged into this branch (its latest repairs of the recorder). The function is written under `neuralsurgeon/` on this branch only, and removed again if it fails. Nothing goes to `main` without the owner.
