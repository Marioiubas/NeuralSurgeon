# ANR-2: can a system choose the right response to a fault it has never seen?

Date: 2026-12-28. Status: **registered, nothing built or run.** Building and running need the owner's yes. It follows [ANR-1](ANR1_RESULTS.md), which showed that there is something to choose when the right answer is known.
Everything is invented: the same tiny network, trained from zero on this computer. No language model is trained. The result says nothing about large training runs.

**The question:** a run is not going well, or perhaps it is. Nobody says what happened. Can a fixed program look at the run, choose one of ten responses and lose fewer steps than simple habits, **on kinds of faults that did not exist when it was written?**

## 1. What others have

- [AUTOTRAINER](https://people.cs.umass.edu/~shiqingma/papers/2021/Zhang2021ICSE.pdf) (2021) watches for five known problems and tries built-in fixes one after another. [DeepDiagnosis](https://arxiv.org/abs/2112.04036) and [DeepFD](https://arxiv.org/abs/2205.01938)
  look for the cause of faults in programs. (Search summaries and titles; the papers were not read in full.)
- What we did not find in a short search: a comparison with going back to a checkpoint in lost computing, on faults the program was not made for, with damaged checkpoints. That is a gap in one search, not proof that there is none.
- What we take from it: **trying things out** is an opponent here.

## 2. The case

One case = one run up to a step R (drawn between 900 and 1,200 for each case), then one decision. Learning task, network, measure ("lost steps") and the ten responses are those of ANR-1, amendment 1 included. `lost` counts from the
undisturbed run of the same seed; steps spent on examining and trying count too.

Checkpoints are kept every 100 steps, the last three are held. Each fault comes in two forms:

| | Begins | Held checkpoints |
|---|---|---|
| **early** | 15 steps before R | the newest is from before the fault: clean |
| **late** | 350 steps before R | all three are from after it: damaged |

A fault either belongs to the data (whoever reads the same data again meets it again) or it happens once and is over at R. Faults that go on for ever are not part of this study: none of the ten responses removes a cause.

**Healthy cases** are runs without any fault. There the right response is `nothing`.

## 3. What a system may see

The record up to R (training loss, gradient size, learning rate, average and spread of the inputs, for every step), the weights and the optimizer now and in the three checkpoints, the step numbers, and 2,048 examination examples. **Not:** that there
is a fault, its kind or form, the validation loss, the undisturbed run. It may run steps to try something out; they are counted.

| System | |
|---|---|
| **`doctor`** | what we build: a fixed program that compares the run with healthy practice runs and with its own past (dead units, Adam's memory against the gradients now, weights, inputs, learning rate, loss), then chooses. It may try things out |
| `simple` | looks at the loss curve only: a jump since the newest checkpoint → `back-new`, no jump → `repair` |
| `try` | runs several responses for a while and goes on with the one that is best on the examination examples. Which and how long: what works best on the practice cases |
| best single response | the best of the ten over all cases, **picked afterwards on the hidden cases themselves**. That favours the opponent |
| `perfect` | the best response for each kind and form, picked afterwards. Only a yardstick |

## 4. Who knows what, and when

1. **Practice:** the four faults of ANR-1 (`spike`, `data`, `units`, `memory`) in both forms, and healthy runs. Seeds 200 to 209 to build, 210 to 219 to check.
2. **Gate before the hidden run**, on seeds 210 to 219: `doctor` chooses `nothing` in at least 90% of 100 healthy cases (seeds 210 to 309) and saves at least 100 steps on average against the best single response. At most three versions are tried.
   If none passes, the study ends there.
3. **Freeze:** `doctor`, `simple`, `try` and all programs are committed and pushed.
4. **Only then a separate AI session invents 14 new kinds of faults** as small programs. It gets the interface, the network, the four known kinds and the rules below, but not `doctor`, not our reasons and not this registration's expectations.
   At least three kinds each from: data, weights, optimizer, a disturbed step (gradient or learning rate). None may be one of the four known ones at another strength. Each has three strengths.
5. A script finds the strength (seeds 200 to 204): the first with which `nothing` loses at least 400 steps (median) in one of the two forms. Kinds that never do are dropped. **The first 12 that remain, in the order of their author, are used.** With fewer than 8
   the study ends.
6. The faults are committed, then the hidden seeds are drawn from a public log entry that does not exist yet at that moment.

**Hidden run:** 10 seeds; 12 new kinds and the 4 known ones, both forms, all ten responses: about 2,900 runs. Plus 100 healthy cases. Because every response is run in every case, each choice can be looked up. No choice is made by hand.

## 5. How it is judged

Forms in which `nothing` loses fewer than 100 steps on the hidden seeds (median) did no harm; they leave D2 and are reported.

| | Question | Holds if |
|---|---|---|
| **D1** | Does it leave healthy runs alone? | `nothing` in at least 90 of 100 healthy cases, and at most 20 lost steps on average over all 100 |
| **D2** | **Is it better than habits, on new kinds?** | against **each** of best single response, `simple` and `try`: at least 100 steps saved on average over the new kinds, and significant |
| **D3** | Is it broadly right? | on at least three quarters of the new kinds it is at most 50 steps worse than the best of the three opponents on that kind |

- **The unit is the kind of fault, not the seed**, because the question is about new kinds: one number for each kind, the average over its forms and the ten seeds. Exact Wilcoxon signed-rank test over the kinds, two-sided, 5%, Holm over the three opponents.
- Reported beside it, without influence: the four known kinds; which share of the distance between the best opponent and `perfect` is closed; early and late apart; every choice of every system.

**Consequences, fixed now**

- **D1, D2 and D3 hold:** ANR-3 (a small language model trained from zero) may be proposed. It needs its own yes, because it is training. `doctor` stays experimental and changes no running training by itself.
- **D1 fails:** `doctor` must not be used without a person, whatever D2 says. ANR-3 is not proposed.
- **D2 or D3 fails:** the best opponent is the recommendation, and the line ends. If `doctor` wins on the known kinds only, that is reported as: it learned four faults, not how to choose.

## 6. The study is worth nothing unless

| | |
|---|---|
| **W1** | `back` in the early form of a fault that is over at R gives exactly the undisturbed run, for every such kind and seed |
| **W2** | in the early form the newest checkpoint equals the undisturbed one, in the late form none of the three does |
| **W3** | the frozen programs are unchanged since before the new faults existed (digests), and no choice uses anything forbidden in section 3 (the program that chooses gets only the permitted data) |
| **W4** | a second program, written without looking at the first, gets the same lost steps |

A new kind that breaks W1 or W2 by its own construction is replaced by the next of the 14 **before** the hidden seeds are drawn. A test of the faults checks this on practice seeds.

## 7. What we expect

On the known kinds `doctor` should win clearly. **On new kinds D2 is doubtful.** Early forms need only `back-new`, and `simple` will often find that too; the difference must come from the late forms. `try` could be the strongest opponent, because it needs no
diagnosis at all.

## 8. What it cannot show

- The author of the new faults is a session of the same kind of AI as the one that builds `doctor`. New to the program does not mean surprising to the world. Real faults may look different.
- One network, one task, one optimizer; thresholds may not carry over. That is for ANR-3.
- The moment of the decision is given. When to look is not studied, and faults that go on are left out.
- 12 kinds are few. A small advantage could be missed.

## 9. Costs and order

One computer, no paid computing. ANR-1 ran 1,230 runs in 54 minutes; about 2,900 runs take **about two hours** at that speed. The session that invents the faults uses model tokens once: expected about 100,000, at most 200,000 in all.

Order: build with tests → practice and gate → freeze → new faults → strengths → seeds → run → raw files committed → counted twice → results. Nothing under `neuralsurgeon/` is changed. If the examination of Adam's memory proves useful, a proper detector is
a separate proposal.
