# NeuroSurgery results

The protocol, written before these runs, is [NEUROSURGERY_PROTOCOL.md](NEUROSURGERY_PROTOCOL.md).
Raw results (every arm's settings, curves, findings, surgery events, journal and
held-out samples) are in [`benchmarks/open_models/neurosurgery/`](../../benchmarks/open_models/neurosurgery/).
Numbers below are from one seed unless stated; they demonstrate the mechanism
and are not effect-size estimates.

Each result directory also holds `intelligenceos.json` (per-arm display records:
model and revision, dataset digests, configuration, environment, findings,
surgery timeline, adapter ancestry, evaluation, artifact digests, limitations),
`computemesh_jobs.json` (one pinned job per arm) and `codeproof_contract.json`
(the evaluation contract, the success rule and its evidence), written by
`experiments/neurosurgery/integrations.py`. Their schemas are this project's own
(version 1); the formats the three systems accept were not available here.

## Experiment A: live learning-rate surgery, SmolLM2-135M-Instruct

Linux, 4 CPU cores, fp32, revision `12fd25f7`. LoRA r=8, AdamW, constant LR 2e-4,
batch 4, 120 steps, seed 0. Fault: from step 30 the learning rate is multiplied
by 50 on every step (`step_hook`). Test split: 80 rows with templates and
vocabulary never seen in training.

| arm | final val loss | test exact match % (95% CI) | test JSON valid % | test items exact % | val exact match % | first finding | intervention |
|---|---|---|---|---|---|---|---|
| baseline (untrained) | – | 0.0 (0.0–4.6) | 5.0 | 0.0 | 0.0 | – | – |
| healthy | 0.0179 | 21.2 (13.7–31.4) | 98.8 | 67.5 | 88.3 | – | – |
| faulty (unchanged control) | 0.0209 | **1.2** (0.2–6.7) | 91.2 | 46.2 | 85.0 | – | – |
| policy, round 1 | 0.0209 | 1.2 (0.2–6.7) | 91.2 | 46.2 | 85.0 | none fired | none |
| policy, round 2 | 0.0023 | 16.2 (9.7–25.8) | 100.0 | 82.5 | 100.0 | step 30 | step 31: `lr_scale` 0.1 |
| **agent (Claude over MCP)** | 0.0167 | **21.2** (13.7–31.4) | 97.5 | 72.5 | 88.3 | step 30 | step 31: `lr` 0.01 → 2e-4 |

![loss curves](../../benchmarks/open_models/neurosurgery/2026-12-13-smollm2-135m/curves.svg)

### What happened

**The fault was real, and it hid in the validation numbers.** The faulty
control's validation exact match (85%) is close to healthy (88%), but on the
held-out test split it fell from 21.2% to 1.2%: the 50x learning rate made the
adapter memorize the training templates. Measuring on the shifted test split is
what showed the damage.

**Round 1: no detector fired.** The loss jumped from 0.16 to 0.69 at step 32 and
recovered within two steps. Against noisy batch-of-4 losses its robust z-score
was 4.2, below `loss_dynamics`' threshold of 10, and no gradient or non-finite
finding appeared. The predetermined rule and the agent were never woken; the
round-1 policy arm is identical to the faulty control. This is reported as a
detection failure, not hidden.

**Change between rounds (Amendment 1 in the protocol).** A new detector,
`lr_jump`, reports a learning rate that held steady and then rose 5x or more in one
step without a surgery operation to explain it. It was written after round 1, so
round 2 is not a blind test of detection. It was validated on the zoo, not on
these runs: the planted case passes on 3 seeds under every capture profile, and
none of 39 healthy-control runs triggers it. Run on the round-1 runs afterwards, it reports
the faulty arm at step 30 and nothing on the healthy arm.

**Round 2, agent arm.** Watch mode held training at the step-30 boundary, the step at which
the fault began, so exactly one update had used the bad rate. Claude then worked
only through the MCP server (`experiments/neurosurgery/mcp_call.py`, one real
server process per call):

1. Read-only (no `--allow-surgery`): `live_status` (paused, review: `lr_jump`),
   `get_findings` (evidence: 2e-4 → 0.01, 50x, persists), `get_scalar lr` (exactly
   2e-4 for steps 0–29, 0.01 at 30, no surgery events), `get_scalar loss` (still
   normal at 0.160), `run_overview` (AdamW).
2. Diagnosis, journaled with `propose_intervention`: a schedule fault upstream of the
   optimizer, not data or gradients; AdamW's step scales with the learning rate, so
   LoRA updates would be ~50x too large from here on. The chosen fix was `lr` back to
   2e-4 rather than the detector's suggested `lr_scale` 0.02: setting the rate
   restores the steady value whether the fault repeats or not, and the logged rate
   shows whether the fix holds. Policy check: no problems.
3. Surgery-enabled server with the policy: `surgery lr 2e-4` (applied at the step
   boundary; the scheduler's base rate rescaled with it), then `resume`.
4. Verification: the logged rate was 2e-4 at every step from 31 to the end, though
   the fault kept multiplying it by 50 each step (the rescaled scheduler base absorbs it).
   The loss rose to at most 0.31 over the next steps (the control reached 0.69) and was back to 0.06 by
   step 42.

The journal (`agent_journal.jsonl`) holds three entries: the proposal, the change and the resume, each with its
reason and evidence. Time from hold to applied change: about 100 s, most of it
reading.

**Round 2, policy arm.** The rule (on a trigger finding, scale LoRA updates by 0.1)
fired at the same hold. It left the effective rate at 1e-3, 5x healthy; validation
reached 100% exact match and validation loss went lowest of all arms (0.0023),
while held-out exact match was 16.2%, below healthy and agent though within
their intervals.

### Verdict against the protocol's success rule

The agent arm's test exact match (21.2%, 95% CI 13.7–31.4) is above the faulty
control's (1.2%, CI 0.2–6.7) and the intervals do not overlap: **success**. It
equals the healthy arm. The predetermined rule also recovered most of the loss
(16.2%). With one seed and overlapping intervals, there is no evidence here that
the agent's choice beat the rule; the difference in mechanism is that the agent
restored the configured rate while the rule's fixed factor left it 5x too high
(higher training fit, lower held-out score in this run).

### Caveats

- One seed, 80 test rows. The intervals are wide.
- The fault is planted and simple; the detector that caught it was added after
  the first round failed to.
- The agent knew a fault had been planted (not where or what). A blind setting,
  where faults are sometimes absent, would also measure false interventions.
- On CPU, so no MPS or CUDA claim is made.

## Experiment A: live learning-rate surgery, Qwen2.5-0.5B-Instruct

Same design, dataset, fault, detectors, policy and success rule as the SmolLM2
run above (round-2 configuration, `lr_jump` included from the start); revision
`7ae55760`, 540,672 trainable LoRA parameters, Linux, 4 CPU cores, fp32, seed 0.

| arm | final val loss | test exact match % (95% CI) | test JSON valid % | test items exact % | val exact match % | first finding | intervention |
|---|---|---|---|---|---|---|---|
| baseline (untrained) | – | 0.0 (0.0–4.6) | 98.8 | 31.2 | 5.0 | – | – |
| healthy | 0.00046 | 43.8 (33.4–54.7) | 100.0 | 86.2 | 100.0 | step 103 (false alarm, see defect 10) | – |
| faulty (unchanged control) | 2.74 | **0.0** (0.0–4.6) | 0.0 | 0.0 | 0.0 | step 30 | – |
| policy | 0.00018 | 76.2 (65.9–84.2) | 100.0 | 97.5 | 100.0 | step 30 | step 31: `lr_scale` 0.1 |
| **agent (Claude over MCP)** | 0.00044 | **52.5** (41.7–63.1) | 100.0 | 82.5 | 100.0 | step 30 | step 31: `lr` 0.01 → 2e-4 |

![loss curves](../../benchmarks/open_models/neurosurgery/2026-12-13-qwen2.5-0.5b/curves.svg)

### What happened

**The fault destroyed the larger model outright.** Unlike SmolLM2, where the
damage only showed on the shifted test split, the Qwen faulty control diverged:
training loss went from 0.004 at step 30 to 0.24, 0.52, 2.0 (step 35), 5.3
(step 60) and ended at 2.5; validation and test JSON validity both fell to 0%.
The faulty arm logged findings (it runs watch mode without pausing), but nothing acted on them.

**Agent arm.** Watch mode held training at step 30 on `lr_jump` (2e-4 → 0.01,
50x). Claude worked only through the MCP server, one real server process per
call:

1. Read-only, with the policy loaded but surgery disabled: `live_status`,
   `get_findings`, `run_overview` (config: lr 2e-4, constant schedule, no warmup;
   AdamW), `get_scalar lr` (exactly 2e-4 for steps 0–29, 0.01 at step 30, no
   surgery event to explain it) and `get_scalar loss` (still 0.002–0.009).
2. Diagnosis, journaled with `propose_intervention` (policy: allowed): the
   observed rate contradicts the configured constant schedule, so this is a
   schedule fault; the adapter already fits the data, and 50x larger AdamW steps
   would throw it out of that minimum. Fix: restore the configured rate.
3. Surgery-enabled server: `surgery lr 2e-4` at step 31 ("scheduler base rate
   rescaled in 1 scheduler(s)"), then `resume`.
4. A second hold at step 35: `loss_dynamics` reported the step-31 loss spike
   (0.24 against a median of 0.015). Claude read the loss and rate again: the
   rate had stayed at 2e-4 and the loss was falling (0.242, 0.108, 0.058, 0.016,
   0.0087 at step 35, back in the pre-fault range), so the spike was the
   after-effect of the single update taken at 0.01. Claude resumed without a
   second change, journaling why.

The logged rate stayed at 2e-4 to the end. The journal holds four entries
(proposal, change, two resumes), each with its reason and evidence.

**Policy arm.** The rule fired at the same hold (update scale 0.1 on the 96 LoRA
tensors, leaving an effective rate of 1e-3, 5x the configured one); at the
step-35 hold it resumed with no further change. It reached the lowest validation
loss and the highest held-out score of all arms, 76.2%, above the healthy run
with non-overlapping intervals.

### Verdict against the protocol's success rule

The agent arm's test exact match (52.5%, 95% CI 41.7–63.1) is above the faulty
control's (0.0%, CI 0.0–4.6) with no overlap: **success**. It is at the healthy
arm's level (43.8%, intervals overlap). The predetermined rule also recovered,
and scored higher (76.2%).

How to read the policy result: the rule did not restore the configured
training; it left training running at 5x the configured rate, and on this model and seed
that rate generalized better to the shifted test split than the configured
2e-4 did. On SmolLM2 the same 5x rate scored *below* healthy. So the
policy-versus-agent comparison in Experiment A is mostly a comparison of two
learning rates after step 30, not of diagnosis quality, and with one seed per
model the direction is not established. The agent's choice reproduces the
configured run (what a user who set 2e-4 asked for); whether a higher rate is
better for this task is a hyperparameter question that a sweep should answer, not an
intervention.

### Caveats

- One seed, 80 test rows; the intervals are wide.
- The healthy arm's wall time (2,458 s) is inflated by another experiment
  sharing the CPU; the other arms took 741–899 s. Wall time is not a result here.
- The agent knew a fault had been planted (not where or what).
- On CPU, so no MPS or CUDA claim is made.

## Experiment D: counterfactual surgery with Replay, SmolLM2-135M-Instruct

`experiments/neurosurgery/counterfactual.py`, Linux CPU, fp32, seed 0. The
same planted fault (learning rate x50 from step 30, here through a `LambdaLR`
scheduler) is recorded once over 70 steps with a snapshot every 10 steps. Replay
then branches from step 31 (the first step after the fault) and trains 39 more
steps under each alternative fix, with no live run involved. Scores: final
validation loss, and greedy test-split scores on 40 rows.

**Replay check: exact.** Before any branch, Replay re-ran steps 31–40 from the
step-30 snapshot and compared them with the recording: 10 steps compared, first
mismatch none, maximum absolute difference 0.0. This shows bit-exact replay on CPU
for this run. No MPS or CUDA claim is made.

| branch (from step 31) | final val loss | Δ val loss vs control | test exact match (40 rows) | test JSON valid | test items exact |
|---|---|---|---|---|---|
| control (fault left in place) | 0.0306 | – | 0.0% | 87.5% | 10.0% |
| `lr` = 2e-4 (restore configured rate) | 0.0400 | +0.0094 | 20.0% | 95.0% | 57.5% |
| `lr_scale` 0.1 | **0.0091** | −0.0216 | 20.0% | **100.0%** | **72.5%** |
| `clip_grad_norm` 0.01 | 5.26 | +5.23 | 0.0% | 0.0% | 0.0% |
| `weight_decay` 0.1 | 0.0220 | −0.0087 | 12.5% | 95.0% | 32.5% |

What this shows, on one seed:

- Replay can rank interventions offline after the fact: one recording, five
  39-step branches, 425 s in total on 4 CPU cores.
- Lowering the effective rate, by restoring it or by scaling updates, recovers held-out
  accuracy (0% → 20%) where the control does not. Validation loss alone would rank
  `lr` restore *below* the control (0.040 vs 0.031) although its held-out scores
  are clearly better: on this task validation loss is a poor guide to
  generalization, as Experiment A also found.
- Gradient clipping is not a remedy for a learning-rate fault under AdamW, whose
  update is roughly invariant to the gradient's scale. Clipping to 0.01 left the run worse than doing
  nothing (loss 5.3). The mechanism of that degradation was not investigated.
- Weight decay helped a little.

Caveats: one seed (noted in the result file), a short 39-step horizon that
favours arms that lower the loss quickly, and 40 test rows. Replay branches use
the recorded data order, so they answer "what if this change had been made at
step 31 on this exact run", not "what happens on average". Raw result:
[`2026-12-13-smollm2-135m-counterfactual/counterfactual.json`](../../benchmarks/open_models/neurosurgery/2026-12-13-smollm2-135m-counterfactual/counterfactual.json).

## Experiments B and C: gradient surgery and selective layer surgery (Replay)

Same recording design as Experiment D (`counterfactual.py --arms BC`), same
planted fault, branches from step 31 over 39 steps, one seed. The replay check
was again exact (steps 31–40, maximum difference 0.0), and the control
reproduced Experiment D's control to the last digit (validation loss
0.030627652…), a second, independent confirmation that replay on CPU is
deterministic.

| branch (from step 31) | final val loss | test exact match (40 rows) | test JSON valid | test items exact |
|---|---|---|---|---|
| control (fault left in place) | 0.0306 | 0.0% | 87.5% | 10.0% |
| **B** `clip_grad_norm` 0.3 | 0.138 | 0.0% | 60.0% | 7.5% |
| **B** `clip_grad_norm` 0.1 | 0.185 | 0.0% | 45.0% | 5.0% |
| **C** freeze adapter, layers 0–14 | 0.0338 | 10.0% | 85.0% | 37.5% |
| **C** freeze adapter, layers 15–29 | 0.0402 | 15.0% | 95.0% | 70.0% |
| **C** freeze adapter, all layers | not measured (failed) | – | – | – |

**B: gradient surgery made things worse, and more so the tighter the clip.**
Together with the 0.01 clip in Experiment D (loss 5.3), all three thresholds
under the recorded 1.0 are worse than the control. Clipping rescales the gradient,
but AdamW's update is roughly invariant to the gradient's scale, so the
learning-rate fault passes through. The consistent direction (the tighter the clip, the worse the result) is
measured; the mechanism behind it is not established.

**C: freezing half the adapter recovered part of the held-out accuracy.**
Freezing either half stops half of the over-large updates. Freezing the late
half kept more structure (items exact 70%, JSON valid 95%) than freezing the early
half. Neither matched a global fix (Experiment D: `lr_scale` 0.1 reached 20% exact match and
72.5% items exact): when the fault is global, a local fix is a partial one.
Which layers to freeze is not identified by any detector here; it was chosen by
design (halves), not diagnosed.

**The freeze-all branch did not run.** With every adapter parameter frozen, the
experiment's training step has nothing to differentiate and `backward()`
raises. Before this campaign that error aborted the whole experiment and
discarded the other arms' results. `ns.experiment` now records the failure on that
arm and runs the rest (defect 13, fixed). Stopping training at step 31 is a
meaningful comparison, but this train step cannot express it; it is reported as not measured.

Raw result: [`counterfactual_bc.json`](../../benchmarks/open_models/neurosurgery/2026-12-13-smollm2-135m-counterfactual/counterfactual_bc.json).

## Experiment E: inference-time activation steering

Reported separately in [WEIGHT_INTERVENTION_RESEARCH.md](WEIGHT_INTERVENTION_RESEARCH.md):
a negative result. A difference-of-means "express" direction added to layer 15 of
the SmolLM2 adapter did not switch held-out "standard" orders to "express"; at the
one usable strength it lowered the express share (14%) below both the unsteered
model (71%) and same-norm random directions (59% on average), and damaged the
other fields. No controlled edit was demonstrated.

## Defects found during this campaign

Prioritized; all fixed and tested unless marked.

| # | defect | effect | status |
|---|---|---|---|
| 1 | Detectors failed on a run still being written: stats rows can reach disk before `tensors.json` names their tensor; `nonfinite` raised `IndexError` | a real error on a live run became an info-level "detector failed" finding, so watch mode and MCP live findings could miss it | fixed (`Run` skips undescribed rows) |
| 2 | `lr` surgery op reported success but a registered LR scheduler put the old rate back on its next step | the most natural agent intervention silently did nothing after one step | fixed (scheduler base rates rescaled; undo restores them) |
| 3 | No detector for a sudden learning-rate jump; `loss_dynamics` cannot see a 50x LR fault through noisy small-batch losses | the planted fault went undetected in round 1 while it destroyed held-out accuracy | fixed (`lr_jump`); the loss-spike threshold is unchanged |
| 4 | `run_overview` over MCP did not serve the run's training config | the agent could not compare the observed rate with the configured one | fixed |
| 5 | `--policy` required `--allow-surgery`; read-only proposals could not be checked against the policy, and `would_be_allowed` mixed the policy verdict with surgery being disabled | the read-only phase of supervised surgery was weaker than designed | fixed (`policy_allows`, `surgery_enabled`) |
| 6 | `lr_jump` reports `persists: true` from a single step after the jump when it fires at the jump | the evidence over-states what is known at that point | open (minor) |
| 7 | Under the `light` profile, the `healthy_negative_loss` control raises a false `exploding_gradients` warning on 2 of 3 seeds | a false alarm on a healthy run under the monitoring profile | open; pre-existing, unrelated to this work |
| 8 | On Apple Silicon with heavy memory pressure, the memory check refuses even a 135M-parameter LoRA job (estimate 2.5 GiB including the 1.25 GiB Metal cache term, against a 2.3 GiB budget) | correct refusal, but the MPS cache term is conservative for small models | open: calibrate the MPS cache term for small models |
| 9 | Replay's counterfactual `lr` / `lr_scale` changes were overwritten by a registered scheduler on the next replayed step (the defect 2 fault, in Replay) | a counterfactual "what if the rate had been restored" branch silently replayed the original rate | fixed (`_apply_changes` rescales scheduler base rates) |
| 10 | `loss_dynamics` judges spikes relative to the recent median only; once loss is near zero, a rise from 7e-4 to 0.005 counts as a spike | a false warning on the healthy Qwen arm at step 103 (logged; in a pausing arm it would have woken the reviewer) | open: add an absolute floor to the spike test |
| 11 | MCP `get_scalar` names its argument `key`; an agent's first guesses (`name`, `scalar`) were rejected | two wasted calls; the error message lists the right signature | open (minor) |
| 12 | Replay snapshots of a LoRA run store the whole model, frozen base weights included (519 MB per snapshot for a 135M model with 540K trainable parameters) | 7 snapshots took 3.6 GB; at 7B this would make snapshotting impractical | fixed: frozen parameters written once with SHA-256 digests, verified on load; measured 518.7 MB → 5.5 MB per snapshot. Experiment D rerun on lean snapshots: every replay check, arm value and test score identical to the original run; snapshot storage 552 MB in total, against 3.6 GB before. |
| 13 | `ns.experiment` aborted on the first arm that raised (a `freeze` change that left nothing to train), discarding every other arm's result | minutes of replay compute lost per failure, and no record of which arm failed | fixed (`ArmRun.error`, `ArmSummary.failed`; the other arms still run) |
| 14 | Experiment reports wrote `NaN` for a failed arm's metrics (`counterfactual_bc.json`), which strict JSON parsers reject | the report could not be ingested by a strict consumer such as IntelligenceOS | fixed: non-finite values written as `null`, each arm has an explicit `status`; all writers use `allow_nan=False`; the committed file was repaired |
