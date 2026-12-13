# NeuroSurgery results

The protocol, written before these runs, is [NEUROSURGERY_PROTOCOL.md](NEUROSURGERY_PROTOCOL.md).
Raw results (every arm's settings, curves, findings, surgery events, journal and
held-out samples) are in [`benchmarks/open_models/neurosurgery/`](../../benchmarks/open_models/neurosurgery/).
Numbers below are from one seed unless stated; they demonstrate the mechanism
and are not effect-size estimates.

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
