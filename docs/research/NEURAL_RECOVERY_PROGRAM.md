# Neural recovery (ANR): plan and review

Date: 2026-12-28. Status: **the line has ended after ANR-2.** ANR-1: there is a choice to make ([results](../../experiments/neural_recovery/ANR1_RESULTS.md)). ANR-2: a program can choose well on faults it has never seen, but saves only 43 steps against a simple habit; the plan asked for 100 ([results](../../experiments/neural_recovery/ANR2_RESULTS.md)). ANR-3 is not proposed. A separate question that came out of it, [CKP-1](../../experiments/checkpoint_check/CKP1_REGISTRATION.md) (which checkpoint is still clean?), is answered with yes for a small world ([results](../../experiments/checkpoint_check/CKP1_RESULTS.md)); an experimental function and the test it must pass first are registered ([CKP-2](../../experiments/checkpoint_check/CKP2_REGISTRATION.md)), built, its gate passed and [frozen](../../experiments/checkpoint_check/CKP2_FREEZE.md); its hidden run is not done yet. The program continues the [Forma Recovery Lab](FORMA_RECOVERY_LAB_ARCHITECTURE.md), whose first two studies have run
([results, WS4 and WS4b](CAMPAIGN_IV_RESULTS.md)).

**The question:** when a training run fails, can a system find out what broke and choose the response that brings it back with the least lost computing, better than simply going back to a checkpoint?

## Where we stand

| Fault (one small network, 10 seeds) | Back to the checkpoint | Best response without going back | Our own surgery |
|---|---:|---:|---:|
| dead units | 10 of 10 | **10 of 10** (`reinit_dead`) | 10 of 10 |
| corrupted inputs | 10 of 10 | 9 of 10 (lower learning rate) | 4 of 10 |
| learning rate far too high | 10 of 10 | 8 of 10 | 8 of 10, the same as removing the fault |

**Going back always worked, for 7% more computing.** One result for surgery held up: dead units. The opponent of any new method is therefore the checkpoint, not "do nothing".

But that comparison favoured the checkpoint. The fault was known, a clean checkpoint lay just before it, and the replay was exact. **Surgery can only be worth something where one of these is missing.** That is the research question.

## What others do

- Large runs go back to the last checkpoint when the loss jumps, by hand or automatically ([K2-V2, 2512.06201](https://arxiv.org/abs/2512.06201); [K2-Horizon, 2611.21003](https://arxiv.org/abs/2611.21003); both from a search summary, not read).
- [HalfBit, 2612.00416](https://arxiv.org/abs/2612.00416) rebuilds lost optimizer state after a GPU failure: 2 to 3 steps behind instead of 100, without going back (abstract read).
- [2601.17483](https://arxiv.org/abs/2601.17483) watches a run and recovers from destabilizing updates on its own (abstract read).
- One search found no common test that compares interventions with checkpoints on the same faults. That is a gap in one search, not proof that there is none.

## The six aims of the proposal

| Aim | What exists | Verdict |
|---|---|---|
| Find the cause | detectors, bisection, exact replay | detectors find *that* and *where*. Cause needs a replay with the suspect removed; this can be done now |
| Predict which response helps | nothing | **the main question**, answered for a small world by [ANR-2](../../experiments/neural_recovery/ANR2_RESULTS.md): better than habits, but by too little. A fixed table from fault to response already failed on two of three faults |
| Compare counterfactual paths | `Replay` with changes | exists for own training loops, repaired in the report below |
| Waste less computing | measured in WS4 | must include the cost of the diagnosis and of failed tries |
| Optimizer, data, numerical, distributed faults | the first three | distributed only after B6c, and in small |
| Improve from verified results | | later, on fresh faults only |

## Steps

| Step | What | Starts when |
|---|---|---|
| **ANR-0** | The tools must be trustworthy: the [Chronos repairs](https://github.com/Marioiubas/NeuralSurgeon/pull/12). Wrong learning rates after a resume and "exact" without a comparison would have made every result here worthless | Chronos has tested them |
| **ANR-1** | Harder faults, where going back is **not** perfect: the fault began before the oldest checkpoint; the bad data comes again on replay; checkpoints are rare; the cause is unknown. Small networks, fresh seeds. Arms: go back, go back further, lower learning rate, surgery, do nothing | ANR-0. The [registration](../../experiments/neural_recovery/ANR1_REGISTRATION.md) says why it does not depend on it |
| **ANR-2** | A rule that chooses the response from the detectors' findings, fixed on practice faults, then tested on **kinds of faults it has never seen**. Opponents: always go back; always the best single response; a perfect chooser | ANR-1 finds at least two faults with different best responses. Otherwise there is nothing to choose, and the line ends |
| **ANR-3** | The same on a small language model trained from zero | not proposed: ANR-2 did not reach its bar |

WS4 and WS4b did not need the old runs to be repeated: they used an in-memory checkpoint and a fixed schedule and never resumed from a stored run with a scheduler. That was read in their code, not tested again.

**Training permission:** ANR-1 and ANR-2 train tiny invented networks from zero, as WS4 did. No language model is fine-tuned; that hold stays.
