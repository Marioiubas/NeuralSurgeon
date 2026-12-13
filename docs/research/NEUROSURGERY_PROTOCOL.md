# NeuroSurgery protocol

This protocol was written before the results it governs. Results are in
[NEUROSURGERY_RESULTS.md](NEUROSURGERY_RESULTS.md); inference-time weight and
activation work is kept apart in [WEIGHT_INTERVENTION_RESEARCH.md](WEIGHT_INTERVENTION_RESEARCH.md).

## Question

Can an agent watch a real language-model fine-tuning run through the
NeuralSurgeon MCP server, diagnose a planted fault, apply a limited live
intervention, and produce a measurable recovery compared with an unchanged
control, without restarting training or replacing the optimizer?

## Task and data

Synthetic order extraction: a customer's free-text order becomes one JSON object
(`customer`, `items` with `product` and `qty`, `shipping`, `city`). The generator is
`experiments/neurosurgery/data.py` (seed 0). There are no real people or orders.

| split | rows | templates | vocabulary |
|---|---|---|---|
| train | 400 | 8 + 3 pickup | names, products, cities from set A |
| validation | 60 | same as train | set A; different rows |
| test | 80 | 5 + 2 pickup, **none shared with train** | set B: **no name, product or city shared** |

The generator asserts that the vocabularies and templates are disjoint. Each
split is versioned with `ns.tune.dataset` and its ID recorded in every result.
Generation is deterministic: the same IDs were produced on Linux and macOS.

## Models

Models are pinned to a hub commit and loaded from safetensors with
`trust_remote_code=False`. The base weights are never modified on disk; every
arm saves its LoRA adapter in its own run directory.

| model | revision | where |
|---|---|---|
| HuggingFaceTB/SmolLM2-135M-Instruct | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | Linux, 4 CPU cores, fp32 |
| Qwen/Qwen2.5-0.5B-Instruct | `7ae557604adf67be50417f59c2c2f167def9a775` | Linux, 4 CPU cores, fp32 |

The plan was an Apple M4 (MPS, bf16). On the day, that machine had about
2.9 GiB available (4.6 GB of swap in use), and `ns.tune.lora`'s memory check
refused every training arm (an estimated 2.5 GiB against a 2.3 GiB budget). The check was left on, as
this protocol requires, and the runs moved to a Linux container with about
15 GiB available. Only the untrained baseline evaluation of SmolLM2 ran on the M4.

Larger models (Qwen2.5-1.5B, 7B) are attempted only if the memory check
admits them. Memory safeguards are never disabled to make a model fit.

## Training

`ns.tune.lora` defaults (r=8, alpha=16, dropout 0.05, peft's default target
modules, AdamW, gradient clipping at 1.0), constant learning rate 2e-4,
batch 4, max length 256, 120 steps, seed 0, validation loss every 10 steps,
`light` capture profile. All arms share the seed, so they share the
initialization and the data order.

## Experiment A: live learning-rate surgery

The fault: from step 30, `step_hook` multiplies the learning rate by 50 on every
step (a broken schedule). The logged learning rate shows it, as it would in a
real run.

| arm | fault | response |
|---|---|---|
| baseline | no training | the base model's scores |
| healthy | none | none |
| faulty | yes | none (the unchanged control) |
| policy | yes | a predetermined rule: on the first review hold caused by `loss_dynamics`, `exploding_gradients` or `nonfinite`, scale LoRA updates by 0.1 (`lr_scale`), then resume |
| agent | yes | an agent (Claude) connected over MCP diagnoses the run and chooses the intervention within the policy below |

Watch mode runs the three trigger detectors every 5 steps in every trained arm.
In the policy and agent arms it holds training at the step boundary when a
new finding appears, so the reaction time of the responder does not let training
continue. In the healthy and faulty arms it only logs, so every arm pays the
same overhead.

The agent's policy (`experiments/neurosurgery/policy.json`): `lr_scale` in
[0.01, 1] on `*lora_*` parameters, `lr` in [1e-6, 1e-3], `clip` max_norm in
[0.05, 5], `snapshot`, `pause`, `resume`; at most 3 changes per run; a reason is
required. Every proposal, change and refusal is journaled in
`<run>/agent_journal.jsonl`. The agent does not see the fault's code; it sees
only what the MCP server serves.

The agent works in two phases: first read-only (it reads the run and records
its diagnosis with `propose_intervention`), then it applies changes with
`surgery`. Where the agent cannot mount the MCP server as a connection, it
calls the real server process through `experiments/neurosurgery/mcp_call.py`,
one call at a time; the server, policy and journal are the same.

### Measures

- Detection: the step at which the first trigger finding is raised, compared with the fault step.
- Time to intervention: wall time from the hold to the first applied change.
- Recovery: validation loss and held-out test scores at the end, against the faulty control and the healthy arm.
- Held-out scores (greedy decoding, `experiments/neurosurgery/evaluate.py`):
  JSON validity, schema validity, exact match (with a 95% Wilson interval),
  customer, shipping and city accuracy, item exact match and item F1.

### What counts as success

The agent arm succeeds if its final test exact match is higher than the faulty
control's by more than the two arms' 95% intervals overlap, or, where
the intervals overlap, if its final validation loss is lower than the control's.
Recovery to the healthy arm's level is reported but not required. One seed
is a demonstration, not an estimate of effect size; repeats are reported
where they were run.

If the fault does not degrade the faulty control, if no finding is raised, or if
the run becomes non-finite before anyone can act, that is reported as such.

## Limits stated in advance

- The fault is planted and the detectors were not tuned on these runs; a
  detector's first abnormal layer is not taken to be the cause.
- MPS kernels are not bitwise deterministic; no deterministic replay is claimed
  on MPS. Counterfactual replay (Experiment D) is run on CPU, where it can be checked.
- The ReLU-specific `reinit_dead` operation is not used on these models (SiLU
  MLPs): it is not appropriate for them.
- Nothing is promoted: adapters are left in their run directories, unregistered.

## Amendment 1 (written after round 1, before round 2)

Round 1 ran as specified above on SmolLM2-135M. The fault was real (the loss
jumped from 0.16 to 0.69 at step 32, and held-out test exact match fell from
21% in the healthy arm to 1% in the faulty arm), but none of the three trigger
detectors fired in any arm: the spike's robust z-score was 4.2 against
noisy batch-of-4 losses, below `loss_dynamics`' threshold of 10. So neither
the predetermined rule nor an agent was ever woken, and the policy arm's
results equal the faulty control's. Round 1 is reported as run.

Change for round 2: a new detector, `lr_jump` (the learning rate was steady for 5
recorded steps, then rose at least 5x in one step without an `lr` surgery
operation to explain it), is added to the triggers. It was written after
seeing round 1, so it is not a blind test of detection. Before round 2, it was
validated on the zoo, not on these runs: a planted case (`lr_schedule_jump`)
passes on 3 seeds under every capture profile, and none of the 39 healthy
control runs (13 cases × 3 seeds) triggers it under any profile. The
`loss_dynamics` threshold is unchanged.

Round 2 reruns the policy and agent arms with the extended triggers. Model,
data, seed, fault and the success rule are unchanged; the healthy and faulty
arms from round 1 are reused as the controls (they had no watch-triggered
behaviour, so the new trigger cannot change them).
