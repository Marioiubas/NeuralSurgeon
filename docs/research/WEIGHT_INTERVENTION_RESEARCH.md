# Weight and activation intervention: research notes

This document is kept separate from training-time surgery on purpose. NeuralSurgeon's
surgery operations (`lr`, `lr_scale`, clipping, freezing, snapshot and undo)
change *how a model trains* and are journaled, policy-limited and reversible.
Editing weights or activations to change *what a trained model says* is a
different claim, with different evidence requirements. Nothing here is shipped as
a product feature, and no modified model is promoted anywhere.

## The question tested

Can an inference-time activation intervention change one field of a fine-tuned
model's structured output in a controlled way: changing that field, leaving the
rest of the output intact, and beating a random intervention of the same size?

## Experiment E: difference-of-means activation steering

Script: [`experiments/neurosurgery/steering.py`](../../experiments/neurosurgery/steering.py).
Raw result: [`benchmarks/open_models/neurosurgery/2026-12-13-smollm2-135m-steering/steering.json`](../../benchmarks/open_models/neurosurgery/2026-12-13-smollm2-135m-steering/steering.json).

Setup:
- SmolLM2-135M-Instruct at revision `12fd25f7`, with the healthy LoRA adapter from
  Experiment A. CPU, greedy decoding, no weights written.
- Direction: at layer 15 of 30, the mean residual activation at the last prompt
  token over training prompts whose answer has `"shipping": "express"`, minus the
  mean over prompts with `"standard"`.
- Intervention: add α × (typical activation norm / 10) × the unit direction to
  layer 15's output at every position. α = 10 would add a vector as long as a
  typical activation (typical norm 144.8; raw direction norm 3.57).
- Targets: the 35 held-out *test* prompts whose correct shipping is `standard`.
- Control: two random directions scaled to the same norm, per α.
- Measured: share of outputs with shipping `express`, share that parse as JSON,
  and share whose other fields (customer, city, items) are all exact.

| α | added norm | steered: → express | steered: JSON valid | steered: other fields exact | random (mean of 2): → express | random: JSON valid | random: other fields exact |
|---|---|---|---|---|---|---|---|
| 0 (no intervention) | 0 | 71.4% | 97.1% | 48.6% | – | – | – |
| 2 | 29.0 | 14.3% | 91.4% | 20.0% | 58.6% (max 91.4%) | 94.3% | 35.7% |
| 4 | 57.9 | 0.0% | 0.0% | 0.0% | 0.0% | 41.4% | 0.0% |
| 8 | 115.8 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

### Findings

1. **The unmodified adapter is already wrong in a consistent direction.** With
   no intervention, 71% of held-out "standard" orders come out as "express". That bias
   comes from fine-tuning on templates the test split does not use; it is
   a finding about the adapter, not about steering.
2. **Steering did not do what it was built to do.** At α = 2 the "express"
   direction *reduced* the share of express answers to 14%, below both the
   unsteered model and the random control (59% on average, 91% for one random
   direction). Sample outputs show the shipping field moving to other values
   (for example `"pickup"`) and item lists being corrupted, not a clean switch.
3. **Side effects dominate.** Every non-zero setting damaged the other fields: at
   α = 2, only 20% of outputs keep customer, city and items exact (49% unsteered).
   At α ≥ 4, both steered and random vectors destroy the output format.
4. **No controlled edit was demonstrated.** On this model, layer, task and
   construction, there is no evidence that this intervention changes the target
   field selectively. Per the campaign's rules, no claim is made that steering or
   weight editing reliably changes a specific behaviour.

### Why it may have failed (hypotheses, not tested)

- The last prompt token may not be where the shipping decision is represented;
  the field is generated many tokens later.
- One layer and one construction (difference of means) were tried. The
  direction's norm (3.6) is small next to the activations (145), so most of what
  was added at α = 2 is scale, not information; random vectors of that size also moved the field.
- 35 targets, one seed, two random controls: the control distribution is thin.

## Requirements before any edit could be called reliable

Any future weight or activation edit evaluated with NeuralSurgeon should report, at
minimum:

- A same-norm random control, and a control on prompts where the target value is
  already correct (does the edit break what was right?).
- The target-field change *and* the off-target damage (format validity, other
  fields), on held-out prompts with templates unseen when the edit was built.
- Several seeds or random directions, with intervals.
- The exact model revision, adapter digest and layer, and a reversible
  application (hooks or a separate adapter), never an in-place overwrite of the
  base weights.

## Relation to the rest of NeuralSurgeon

- **Supported now:** training-time surgery (Experiment A), counterfactual Replay
  of training-time changes (Experiment D), and read-only inspection of
  activations through recording and MCP.
- **Research only:** inference-time activation steering, as above; no API
  surface, no MCP tool.
- **Not attempted:** direct weight editing of facts or concepts (rank-one or
  similar editors). Doing it responsibly needs the controls above, and the
  experiment here shows how easily a plausible-looking intervention fails them.
