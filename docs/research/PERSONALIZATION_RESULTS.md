# Personalization results

Studies of changing a pretrained model's behaviour for one business without
fine-tuning. Every study is pre-registered before it runs; deviations are stated.
All business data is synthetic (fictional company "Northwind Supplies" and other
invented companies). Everything ran locally on CPU.

## Study 1: activation steering toward concise support replies

Protocol: [ACTIVATION_STEERING_PROTOCOL.md](ACTIVATION_STEERING_PROTOCOL.md).
Model: Qwen2.5-0.5B-Instruct, revision `7ae5576`, fp32, greedy decoding, at most 120 new tokens.
Data: `experiments/personalization/support_data.py`, seed 0; 64 construction pairs,
24 calibration and 48 test conversations, with disjoint names, cities, order numbers
and message wording between splits (SHA-256 per split in
`data_manifest.json`).
Raw results: [`benchmarks/open_models/personalization/2026-12-14-qwen05b-steering-concise/`](../../benchmarks/open_models/personalization/2026-12-14-qwen05b-steering-concise/).

The earlier, negative steering attempt (Experiment E in
[WEIGHT_INTERVENTION_RESEARCH.md](WEIGHT_INTERVENTION_RESEARCH.md)) pushed one
fixed vector at every position and broke the output at useful strengths. This
design differs: a direction from matched concise and verbose replies to the same
conversations, a strength proportional to the layer's own activation norm,
choice of layer and strength on a separate calibration split, three direction
seeds, and random, shuffled and reversed controls.

### Calibration (chooses the setting; not the result)

Unsteered: 4% concise and correct. Of the 15 layer × strength settings, the best
was layer 12 at α = 0.5 (62.5%); layer 16 at α = 0.5 reached 54%. At α = 1.0
every layer collapsed to fragments of 1 to 21 words.

### Test, pre-registered measure

`concise_correct`: at most 40 words, contains every required fact string (the
order number plus the amount, date or city), and not degenerate.

| Arm (48 conversations) | concise_correct | facts kept | mean words |
|---|---|---|---|
| none | 10.4% | 35% | 59 |
| prompt ("Keep your reply under 40 words.") | 27.1% | 27% | 13 |
| steer+, seed 0 | 66.7% | 67% | 15 |
| steer+, seed 1 | 72.9% | 73% | 14 |
| steer+, seed 2 | 70.8% | 71% | 15 |
| steer−, seed 0 | 0% | 0% | 92 |
| random direction ×3 | 0%, 0%, 0% | 8%, 2%, 52% | 65 to 88 |
| shuffled-sign direction | 0% | 0% | 103 |
| prompt + steer, seed 0 | 41.7% | 42% | 6 |

Exact McNemar tests: each seed against none, p ≤ 5 × 10⁻⁷; each against the prompt,
p ≤ 0.001; prompt + steer against the prompt, p = 0.25.

**Verdict under the pre-registered rule: success**, in all three seeds, and
"useful compared with prompting" also holds. Reversing the direction makes replies
longer, and every random and shuffled control scores 0%, so the effect comes from
the learned direction and not from perturbation of that size.

### Meaning audit (after the run; not pre-registered)

The pre-registered measure checks length and the presence of fact strings, not
whether the reply is true. Reading the samples showed replies that pass it while
saying the wrong thing, so every test reply of three arms was regenerated
(identical scores to the main run: 5, 13 and 34 of 48) and read. A reply counts
as faithful if it passes the measure and its statement of the resolution is not
false or self-contradictory. One rater, not blind to the arm, after the run:
treat it as a check, not a measurement.

| Arm | concise_correct | faithful | passing but unfaithful |
|---|---|---|---|
| none | 5 / 48 | 5 / 48 | 0 |
| prompt | 13 / 48 | 12 / 48 | 1 |
| steer+, seed 2 (median) | 34 / 48 | 12 / 48 | 22 |

Steering against the prompt on faithful replies: 6 conversations only steering
got right, 6 only the prompt got right (McNemar p = 1.0). Against none: 11 against 4 (p = 0.12).

The steered model falls into a few fixed templates that keep the strings and
lose the meaning:

- cancellations: "To withdraw NW-86562, you need to cancel the order. The refund
  amount is €319.13." The order is already cancelled.
- address changes: "The order NW-81426 was not delivered to Montreal." and "To
  change the order NW-81861 from Hanoi to Hanoi, …". The address was changed.
- replacements: "Replacement for NW-87168 was not shipped on 3 March". It ships
  on 3 March.
- refunds: "The refund was approved for order NW-87302." It states the amount
  in 2 of 8 refund replies; the prompt arm states it in 6 of 8.
- delays: in 3 of 8 it said a delayed order "was delivered on" the new date.

**Conclusion.** The direction does what it was built to do: it reliably makes
replies short (about 15 words), and the pre-registered result holds. It does not
make them better. On replies that are short, complete and true, it ties a
one-sentence prompt instruction, and it makes confident false statements in
about two-thirds of its passing replies (22 of 34). For customer-facing text this is a negative
result: a concision direction learned from 48 pairs is not a substitute for an
instruction, and the pre-registered measure was too weak to show that. Future
protocols in this series must include a meaning check (blind, preferably two
raters or a checked rubric) in the primary measure.

Cost: building the directions took 409 s for five layers (64 pairs); each
direction is 3.6 KB; no weights change. Steered replies took 52 to 60 s for 48
conversations against 113 s unsteered, because they are shorter.

## Study 2: rank-one weight edits of fictional business facts

Protocol: [WEIGHT_SURGERY_PROTOCOL.md](WEIGHT_SURGERY_PROTOCOL.md). The full run on
Qwen2.5-0.5B is queued; results will be added here.

A smoke run on SmolLM2-135M-Instruct (3 test facts, 2 candidate layers, a reduced
probe set; a check that the code works, not a result) showed the following.

- **Exact edit prompt:** the edit produced the new fact on all 3 prompts.
- **Paraphrases:** it carried over to only 1 of 9 reworded prompts.
- **Other companies:** 89% of their prompts were unchanged.
- **Wider effects:** known facts and perplexity were unaffected.
- **In context:** stating the fact in the prompt was correct on all 12 prompts.
- **Contradictory update:** it replaced the old value with the new one.
- **Revert:** restored the weights bit for bit.
